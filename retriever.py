"""
Araç araması: verilen ifadelere en yakın araçları bulur.

1. Her ifadenin embedding'i alınır (ifade + genel bir talimat; mesajın tamamı eklenmez, yoksa aynı mesajın bütün
   ifadeleri birbirine benzer).
2. İfade araç metinleriyle karşılaştırılır. Bir aracın birden çok metni vardır; en yüksek kosinüs skoru sayılır.
3. Alan verildiyse o alandaki ilk agent_top_k araç skoruna bakılmadan gelir: alanı asistan seçti, uygunluğa ajan karar
   verir. Alan verilmediyse (ajansız tek döngü) bütün araçlarda aranır ve min_score'un altındakiler elenir.
4. İfadelerin araçları birleşir, skora göre sıralanır, max_selected_tools ile kesilir.
"""
import asyncio
import hashlib
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import flow_trace
from config import get_embeddings
from tools_pool import ALL_TOOLS, TOOL_DOMAINS, build_tool_documents_by_domain

logger = logging.getLogger(__name__)

DEFAULT_QUERY_INSTRUCTION = "Verilen kurumsal işlem talebini gerçekleştiren aracı bul"

# İfade başına bağlanan araç. Dev'de 3 -> 4: forward_email gibi 4. sıradaki doğru araçlar da bağlanıyor;
# yanlış araç/yanlış yazma artmadı.
DEFAULT_AGENT_TOP_K = 4


@dataclass(frozen=True)
class ToolSearchHit:
    """Bir ifade için bulunan araç."""
    tool_name: str
    domain: str
    score: float            # kosinüs benzerliği
    matched_text: str       # aracın ifadeye en yakın metni


@dataclass
class ToolRetrievalResult:
    tool_names: List[str] = field(default_factory=list)                                 # bağlanacak araçlar
    query_candidates: Dict[str, List[ToolSearchHit]] = field(default_factory=dict)      # ifade -> bulunanlar


class DomainToolRetriever:
    """
    min_score:          alan verilmeden yapılan aramada alt sınır.
    query_instruction:  Instruct tipi embedding modelleri (Qwen3-Embedding, e5-instruct vb.) için sorgu talimatı;
                        instruct olmayan bir modelde None ver.
    cache_dir:          araç vektörlerinin disk önbelleği; None ise kapalı.
    """

    def __init__(self, min_score: float = 0.55, max_selected_tools: int = 10, agent_top_k: int = DEFAULT_AGENT_TOP_K,
                 query_instruction: Optional[str] = DEFAULT_QUERY_INSTRUCTION, embed_batch_size: int = 64,
                 cache_dir: Optional[str] = ".tool_index_cache", embeddings: Any = None):
        self.min_score = min_score
        self.max_selected_tools = max_selected_tools
        self.agent_top_k = agent_top_k
        self.query_instruction = query_instruction
        self.embeddings = embeddings or get_embeddings()

        documents = [d for docs in build_tool_documents_by_domain().values() for d in docs
                     if d.metadata.get("tool_name") in ALL_TOOLS]
        self._doc_texts: List[str] = [d.page_content for d in documents]
        self._doc_tools: List[str] = [d.metadata["tool_name"] for d in documents]

        logger.info("[Tool RAG] Araç indeksi hazırlanıyor...")
        vectors = self._embed_documents_cached(self._doc_texts, embed_batch_size, cache_dir)
        self._doc_matrix = self._normalize(np.asarray(vectors, dtype=np.float32))
        self.tool_count = len(set(self._doc_tools))
        logger.info(f"[Tool RAG] {self.tool_count} araç / {len(self._doc_texts)} vektör indekslendi")

    # ------------------------------------------------------------ embedding

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def _embedding_namespace(self) -> Optional[str]:
        for attr in ("model", "model_name", "model_id", "deployment"):
            value = getattr(self.embeddings, attr, None)
            if isinstance(value, str) and value:
                return f"{type(self.embeddings).__name__}:{value}"
        return None

    def _embed_documents_cached(self, texts: List[str], batch_size: int, cache_dir: Optional[str]) -> List[np.ndarray]:
        """
        Araç metinlerini embed eder; aynı model + aynı metin için diskteki vektörü yeniden kullanır. Model adı tespit
        edilemezse önbellek kapalıdır (yanlış modelin vektörünü kullanmaktansa yeniden hesaplamak daha güvenli).
        """
        namespace = self._embedding_namespace() if cache_dir else None
        cache: Dict[str, np.ndarray] = {}
        cache_file = None
        if namespace:
            os.makedirs(cache_dir, exist_ok=True)
            cache_file = os.path.join(cache_dir, f"tool_vectors_{hashlib.sha256(namespace.encode()).hexdigest()[:16]}.npz")
            if os.path.exists(cache_file):
                try:
                    data = np.load(cache_file)
                    cache = {k: data[k] for k in data.files}
                except Exception as exc:        # bozuk önbellek: yok say
                    logger.warning(f"[Tool RAG] Önbellek okunamadı, yeniden hesaplanacak: {exc}")
        elif cache_dir:
            logger.info("[Tool RAG] Embedding model adı bulunamadı; vektör önbelleği kapalı.")

        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        for start in range(0, len(missing), batch_size):
            idx = missing[start:start + batch_size]
            for i, v in zip(idx, self.embeddings.embed_documents([texts[i] for i in idx])):
                cache[keys[i]] = np.asarray(v, dtype=np.float32)
        if cache_file and missing:
            np.savez(cache_file, **{k: cache[k] for k in set(keys)})
        logger.info(f"[Tool RAG] {len(texts) - len(missing)} vektör önbellekten, {len(missing)} vektör yeni hesaplandı.")
        return [cache[k] for k in keys]

    async def _embed_queries(self, texts: List[str]) -> np.ndarray:
        vectors = await asyncio.gather(*(self.embeddings.aembed_query(t) for t in texts))
        return self._normalize(np.asarray(vectors, dtype=np.float32))

    # ---------------------------------------------------------------- arama

    def _search(self, query_vector: np.ndarray, domain: Optional[str]) -> List[ToolSearchHit]:
        """İfadeye en yakın agent_top_k araç, en yakından başlayarak."""
        best: Dict[str, Tuple[float, int]] = {}
        for i, (name, score) in enumerate(zip(self._doc_tools, (self._doc_matrix @ query_vector).tolist())):
            if domain and TOOL_DOMAINS[name] != domain:
                continue
            if name not in best or score > best[name][0]:
                best[name] = (score, i)
        ranked = sorted(best, key=lambda n: best[n][0], reverse=True)[:self.agent_top_k]
        return [ToolSearchHit(n, TOOL_DOMAINS[n], best[n][0], self._doc_texts[best[n][1]])
                for n in ranked if domain or best[n][0] >= self.min_score]

    def _merge(self, candidates: Dict[str, List[ToolSearchHit]]) -> Tuple[List[str], List[str]]:
        """Bütün ifadelerin araçları, skora göre: (bağlanacaklar, sınır nedeniyle atlananlar)"""
        scores: Dict[str, float] = {}
        for hit in (h for hits in candidates.values() for h in hits):
            scores[hit.tool_name] = max(scores.get(hit.tool_name, 0.0), hit.score)
        names = sorted(scores, key=lambda n: scores[n], reverse=True)
        return names[:self.max_selected_tools], names[self.max_selected_tools:]

    async def retrieve(self, task: str, queries: Optional[List[str]] = None, domain: Optional[str] = None) -> ToolRetrievalResult:
        """İfadelerin araçlarını bulur. Boş ve tekrar eden ifadeler atlanır; hiç ifade kalmazsa task ile aranır."""
        cleaned = [q.strip() for q in queries or [] if q and q.strip()] or [q for q in [task.strip()] if q]
        unique: Dict[str, str] = {}
        for q in cleaned:
            unique.setdefault(q.casefold(), q)
        if not unique:
            return ToolRetrievalResult()

        texts = [f"Instruct: {self.query_instruction}\nQuery: {q}" if self.query_instruction else q for q in unique.values()]
        with flow_trace.span("search", domain or "bütün alanlar", queries=list(unique.values()), embedding_texts=texts) as got:
            vectors = await self._embed_queries(texts)
            candidates = {q: self._search(v, domain) for q, v in zip(unique.values(), vectors)}
            names, dropped = self._merge(candidates)
            got.update(bound=names, dropped=dropped, candidates={q: [
                {"tool": h.tool_name, "score": round(h.score, 3), "matched_text": h.matched_text} for h in hits] for q, hits in candidates.items()})
        if dropped:
            logger.warning(f"[Tool RAG] max_selected_tools sınırı nedeniyle atlanan araçlar: {dropped}")
        logger.info(f"[Tool RAG | {domain or 'bütün alanlar'}] {self.tool_count} araçtan {len(names)}: {', '.join(names) or '-'}")
        return ToolRetrievalResult(names, candidates)
