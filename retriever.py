#retriever
"""
Tool RAG: kurumsal araç havuzu üzerinde araç arama ve seçme.

Akış (alt sorgu başına):
1. Sorgu embedding'i alınır (yalnızca alt sorgu + genel bir talimat; ana görev
   metni ve alana özel ipuçları sorguya EKLENMEZ).
2. Ajanın domain'i verilmişse önce o domain'in araçları arasında aranır.
   Domain içinde eşiği geçen aday yoksa veya başka domain'de belirgin biçimde
   daha güçlü bir aday varsa global sonuçlara düşülür.
3. Aynı araca ait vektörlerden yalnızca en yüksek skorlusu tutulur.
4. (Opsiyonel) BM25 sonuçları dense sonuçlarla RRF ile birleştirilir.
5. selection_mode="agent" (varsayılan): min_score'u geçen en iyi agent_top_k
   aday ajana verilir; seçimi veya no_suitable_tool ile reddi ajan yapar.
   Orkestratör alan içi aramada eşiği kapatır (apply_min_score=False): ilk
   agent_top_k aday skora bakılmadan döner.
   selection_mode="reranker": en iyi aday belirgin biçimde öndeyse LLM
   çağrılmadan kilitlenir; değilse LLM reranker tek araç seçer.
6. Seçilen araçlar skora göre sıralanıp max_selected_tools ile kesilir.

Skorlar kosinüs benzerliğidir (InMemoryVectorStore ile aynı), bu yüzden
önceki min_score / margin değerleri anlamını korur. Yine de eşikler
evals/eval_retrieval.py ile kalibre edilmelidir.
"""

import asyncio
import hashlib
import logging
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from pydantic import BaseModel, Field

from langchain_core.tools import BaseTool

import llm_trace
from config import get_embeddings, get_router_llm
from tools_pool import (
    ALL_TOOLS,
    TOOL_DOMAINS,
    build_tool_documents_by_domain,
)

logger = logging.getLogger(__name__)


DEFAULT_QUERY_INSTRUCTION = (
    "Verilen kurumsal işlem talebini gerçekleştiren aracı bul"
)


# ---------------------------------------------------------------------------
# Yapılandırılmış LLM çıktısı
# ---------------------------------------------------------------------------

class ToolSelection(BaseModel):
    """Tek bir alt sorgu için LLM seçicisinin verdiği karar."""

    query_index: int = Field(
        description="Alt sorgunun listedeki 1 tabanlı sıra numarası."
    )
    tool_name: Optional[str] = Field(
        default=None,
        description=(
            "Seçilen aracın birebir adı. "
            "Adaylardan hiçbiri uygun değilse null."
        ),
    )
    reason: str = Field(default="", description="Seçimin kısa gerekçesi.")


class SelectedTools(BaseModel):
    """LLM reranker'ın yapılandırılmış çıktısı."""

    selections: List[ToolSelection] = Field(
        default_factory=list,
        description="Her belirsiz alt sorgu için yapılan araç seçimi.",
    )


# ---------------------------------------------------------------------------
# Sonuç veri yapıları
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolSearchHit:
    """Bir alt sorgu için tekilleştirilmiş araç adayı."""

    tool_name: str
    domain: str
    score: float                 # dense kosinüs skoru (eşikler bununla çalışır)
    matched_text: str
    source: str
    bm25: float = 0.0
    dense_rank: int = 0          # 1 tabanlı
    bm25_rank: int = 0           # 1 tabanlı, BM25 sinyali yoksa 0
    fused: float = 0.0           # hibrit modda RRF skoru


# Ajan modunda alt sorgu başına ajana bağlanan aday sayısı. Dev'de 3 -> 4: forward_email
# gibi 4. sıradaki doğru araçlar da bağlanıyor; yanlış araç/yanlış yazma artmadı.
DEFAULT_AGENT_TOP_K = 4


@dataclass
class QueryResolution:
    """Bir alt sorgunun nasıl çözüldüğü (izleme ve eval için)."""

    query: str
    hits: List[ToolSearchHit] = field(default_factory=list)
    selected_tool: Optional[str] = None
    mode: str = "none"           # agent_candidates | auto_lock | reranker | reranker_fallback | reranker_timeout | reranker_error | no_reranker | none
    searched_scope: str = "global"   # domain adı veya "global"
    used_global_fallback: bool = False
    candidates: List[str] = field(default_factory=list)   # agent modunda ajana verilen adaylar
    # Domain-öncelikli aramada iki listenin en iyi adayı (aday filtresinden sonra); alan
    # dışı skor yönlendirmesi (AssistantOrchestrator.reroute_margin) bunları karşılaştırır.
    domain_top: Optional[ToolSearchHit] = None
    global_top: Optional[ToolSearchHit] = None


@dataclass
class ToolRetrievalResult:
    """Tool RAG işleminin ayrıntılı sonucu."""

    tools: List[BaseTool] = field(default_factory=list)
    hits: List[ToolSearchHit] = field(default_factory=list)
    used_llm: bool = False
    confidence: float = 0.0
    query_candidates: Dict[str, List[ToolSearchHit]] = field(default_factory=dict)
    resolutions: List[QueryResolution] = field(default_factory=list)
    requested_domain: Optional[str] = None

    @property
    def tool_names(self) -> List[str]:
        return [tool.name for tool in self.tools]

    @property
    def domains(self) -> List[str]:
        return sorted({TOOL_DOMAINS[n] for n in self.tool_names if n in TOOL_DOMAINS})

    @property
    def foreign_tools(self) -> List[str]:
        """İstenen domain dışından seçilen araçlar."""
        if not self.requested_domain:
            return []
        return [
            n for n in self.tool_names
            if TOOL_DOMAINS.get(n) != self.requested_domain
        ]

    @property
    def fallback_queries(self) -> List[str]:
        return [r.query for r in self.resolutions if r.used_global_fallback]


# ---------------------------------------------------------------------------
# Türkçe için hafif BM25
# ---------------------------------------------------------------------------

_TR_STOPWORDS = {
    "ve", "ile", "için", "bir", "bu", "şu", "da", "de", "mi", "mı", "mu", "mü",
    "ya", "ne", "çok", "daha", "en", "gibi", "olarak", "veya", "ise", "ki",
    "beni", "bana", "benim", "ben", "sen", "o", "her", "tüm", "yap", "et",
}


def _tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def tokenize_tr(text: str, stem_len: int = 5) -> List[str]:
    """
    Basit Türkçe tokenizasyon: küçük harf, kelimelere ayır, ilk N harfe kırp.

    Türkçe eklemeli olduğu için "maaşımın", "maaşı", "maaş" gibi biçimleri
    birleştirmenin ucuz ve oldukça etkili yolu kelimenin ilk 5 harfini
    almaktır (F5 stemming).
    """
    tokens = re.findall(r"\w+", _tr_lower(text))
    return [t[:stem_len] for t in tokens if t not in _TR_STOPWORDS and len(t) > 1]


class _BM25:
    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tf = [Counter(doc) for doc in corpus]
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_len) / len(corpus)) if corpus else 0.0
        df: Counter = Counter()
        for doc in corpus:
            df.update(set(doc))
        n = len(corpus)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query_tokens: List[str]) -> List[float]:
        out: List[float] = []
        for tf, dl in zip(self.doc_tf, self.doc_len):
            s = 0.0
            for t in query_tokens:
                f = tf.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            out.append(s)
        return out


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class DomainToolRetriever:
    """
    Domain-öncelikli, global yedekli araç retriever'ı.

    Parametreler:
        min_score:          En iyi dense adayın geçmesi gereken alt sınır.
        score_margin:       En iyi adaya bu kadar yakın adaylar listede kalır.
        auto_lock_margin:   1. ve 2. aday arası fark bunu geçerse LLM çağrılmaz.
        cross_domain_margin: Domain-öncelikli aramada, başka domain'in en iyi
                            adayı domain içindeki en iyi adayı bu kadar geçerse
                            global sonuçlar kullanılır (retrieve(...,
                            cross_domain_fallback=False) ile o çağrı için kapanır).
        use_hybrid:         BM25 + dense (RRF) birleşimi.
        query_instruction:  Instruct tipi embedding modelleri (Qwen3-Embedding,
                            e5-instruct vb.) için sorgu talimatı. Instruct
                            olmayan bir model kullanıyorsan None ver.
        selection_mode:     "agent" (varsayılan): her alt sorgu için en iyi agent_top_k
                            aday ajana verilir; seçimi (veya no_suitable_tool ile
                            reddi) ajan yapar. Otomatik kilit ve reranker kullanılmaz.
                            "reranker": eski akış; tek araç seçilip ajana verilir.
        agent_top_k:        agent modunda alt sorgu başına aday sayısı.
        reranker_timeout:   Reranker LLM çağrısı için saniye cinsinden üst sınır.
                            Aşılırsa en iyi vektör adayı kullanılır; yerel model
                            takılırsa kullanıcı isteği sonsuza kadar beklemez.
        reranker_mode:      "text" (varsayılan): model "1: araç_adı" satırları
                            yazar, kod ayrıştırır. "structured": with_structured_output.
                            Yerel sunucularda JSON'a zorlanmış (guided) üretim ara
                            ara takılabildiği için düz metin daha güvenilirdir.
        cache_dir:          Araç vektörlerinin disk önbelleği. None ise kapalı.
        embeddings / selector_llm: Test ve eval için dışarıdan verilebilir.
    """

    def __init__(
        self,
        k_per_subquery: int = 5,
        score_margin: float = 0.10,
        min_score: float = 0.55,
        embed_batch_size: int = 64,
        use_reranker: bool = True,
        max_selected_tools: int = 10,
        auto_lock_margin: float = 0.10,
        cross_domain_margin: float = 0.10,
        use_hybrid: bool = False,
        reranker_timeout: float = 15.0,
        reranker_mode: str = "text",
        selection_mode: str = "agent",
        agent_top_k: int = DEFAULT_AGENT_TOP_K,
        rrf_k: int = 60,
        bm25_top_n: int = 2,
        query_instruction: Optional[str] = DEFAULT_QUERY_INSTRUCTION,
        cache_dir: Optional[str] = ".tool_index_cache",
        embeddings: Any = None,
        selector_llm: Any = None,
    ):
        self.k_per_subquery = k_per_subquery
        self.score_margin = score_margin
        self.min_score = min_score
        self.use_reranker = use_reranker
        self.max_selected_tools = max_selected_tools
        self.auto_lock_margin = auto_lock_margin
        self.cross_domain_margin = cross_domain_margin
        self.use_hybrid = use_hybrid
        self.reranker_timeout = reranker_timeout
        if reranker_mode not in {"text", "structured"}:
            raise ValueError("reranker_mode 'text' veya 'structured' olmalı")
        self.reranker_mode = reranker_mode
        if selection_mode not in {"agent", "reranker"}:
            raise ValueError("selection_mode 'agent' veya 'reranker' olmalı")
        self.selection_mode = selection_mode
        self.agent_top_k = agent_top_k
        self.rrf_k = rrf_k
        self.bm25_top_n = bm25_top_n
        self.query_instruction = query_instruction

        self.embeddings = embeddings or get_embeddings()

        # --- Doküman listesi -------------------------------------------------
        self._doc_texts: List[str] = []
        self._doc_tools: List[str] = []
        self._doc_domains: List[str] = []
        self._doc_sources: List[str] = []

        for domain, documents in build_tool_documents_by_domain().items():
            for document in documents:
                tool_name = document.metadata.get("tool_name")
                if not tool_name or tool_name not in ALL_TOOLS:
                    continue
                self._doc_texts.append(document.page_content)
                self._doc_tools.append(tool_name)
                self._doc_domains.append(
                    TOOL_DOMAINS.get(tool_name, document.metadata.get("domain") or domain)
                )
                self._doc_sources.append(document.metadata.get("source", "unknown"))

        logger.info("[Tool RAG] Araç indeksi hazırlanıyor...")
        vectors = self._embed_documents_cached(
            self._doc_texts, batch_size=embed_batch_size, cache_dir=cache_dir
        )
        self._doc_matrix = self._normalize(np.asarray(vectors, dtype=np.float32))

        self._bm25 = _BM25([tokenize_tr(t) for t in self._doc_texts])

        self.vector_count = len(self._doc_texts)
        self.tool_count = len(set(self._doc_tools))
        self.domains = sorted(set(self._doc_domains))

        logger.info(
            f" - {self.tool_count} tool / {self.vector_count} vektör indekslendi "
            f"(hibrit={'açık' if use_hybrid else 'kapalı'})"
        )

        if selector_llm is not None:
            self.selector_llm = selector_llm
        elif not use_reranker or selection_mode == "agent":
            self.selector_llm = None
        elif reranker_mode == "structured":
            self.selector_llm = get_router_llm().with_structured_output(SelectedTools)
        else:
            self.selector_llm = get_router_llm()

    # ------------------------------------------------------------------ embed

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        if matrix.ndim == 1:
            norm = np.linalg.norm(matrix)
            return matrix / norm if norm else matrix
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def _embedding_namespace(self) -> Optional[str]:
        for attr in ("model", "model_name", "model_id", "deployment"):
            value = getattr(self.embeddings, attr, None)
            if isinstance(value, str) and value:
                return f"{type(self.embeddings).__name__}:{value}"
        return None

    def _embed_documents_cached(
        self,
        texts: List[str],
        batch_size: int,
        cache_dir: Optional[str],
    ) -> List[List[float]]:
        """
        Araç metinlerini embed eder; aynı model + aynı metin için diskteki
        vektörü yeniden kullanır. Model adı tespit edilemezse önbellek kapalıdır
        (yanlış modelin vektörünü kullanmaktansa yeniden hesaplamak daha güvenli).
        """
        namespace = self._embedding_namespace() if cache_dir else None
        cache: Dict[str, np.ndarray] = {}
        cache_file = None

        if namespace:
            os.makedirs(cache_dir, exist_ok=True)
            ns_hash = hashlib.sha256(namespace.encode()).hexdigest()[:16]
            cache_file = os.path.join(cache_dir, f"tool_vectors_{ns_hash}.npz")
            if os.path.exists(cache_file):
                try:
                    data = np.load(cache_file)
                    cache = {k: data[k] for k in data.files}
                except Exception as exc:  # bozuk önbellek -> yok say
                    logger.warning(f" [Tool RAG] Önbellek okunamadı, yeniden hesaplanacak: {exc}")
        elif cache_dir:
            logger.info(" [Tool RAG] Embedding model adı bulunamadı; vektör önbelleği kapalı.")

        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in cache]

        for start in range(0, len(missing), batch_size):
            idx = missing[start:start + batch_size]
            vecs = self.embeddings.embed_documents([texts[i] for i in idx])
            for i, v in zip(idx, vecs):
                cache[keys[i]] = np.asarray(v, dtype=np.float32)

        if cache_file and missing:
            np.savez(cache_file, **{k: cache[k] for k in set(keys)})

        logger.info(
            f" [Tool RAG] {len(texts) - len(missing)} vektör önbellekten, "
            f"{len(missing)} vektör yeni hesaplandı."
        )
        return [cache[k] for k in keys]

    def _format_query(self, sub_query: str) -> str:
        """
        Embedding modeline yalnızca alt sorgu gider. Ana görev metni eklenmez:
        aksi halde aynı görevin bütün alt sorguları birbirine benzer ve
        ayırt edilemez hale gelir.
        """
        if not self.query_instruction:
            return sub_query
        return f"Instruct: {self.query_instruction}\nQuery: {sub_query}"

    async def _embed_queries(self, queries: List[str]) -> np.ndarray:
        formatted = [self._format_query(q) for q in queries]
        vectors = await asyncio.gather(
            *[self.embeddings.aembed_query(text) for text in formatted]
        )
        return self._normalize(np.asarray(vectors, dtype=np.float32))

    # ---------------------------------------------------------------- scoring

    def score_tools(
        self,
        query_vector: np.ndarray,
        sub_query: str,
        domain: Optional[str] = None,
    ) -> List[ToolSearchHit]:
        """
        Bir alt sorgu için (domain filtresiyle veya global) tüm araçların
        dense, BM25 ve RRF skorlarını hesaplar. Dense skora göre sıralı döner.
        Eval betiği de bunu kullanır.
        """
        sims = self._doc_matrix @ query_vector
        bm25_scores = self._bm25.scores(tokenize_tr(sub_query)) if self.use_hybrid else None

        best_dense: Dict[str, Tuple[float, int]] = {}
        best_bm25: Dict[str, float] = defaultdict(float)

        for i, tool_name in enumerate(self._doc_tools):
            if domain and self._doc_domains[i] != domain:
                continue
            s = float(sims[i])
            if tool_name not in best_dense or s > best_dense[tool_name][0]:
                best_dense[tool_name] = (s, i)
            if bm25_scores is not None:
                best_bm25[tool_name] = max(best_bm25[tool_name], bm25_scores[i])

        dense_order = sorted(best_dense, key=lambda n: best_dense[n][0], reverse=True)
        dense_rank = {n: r for r, n in enumerate(dense_order, start=1)}

        bm25_rank: Dict[str, int] = {}
        if bm25_scores is not None:
            positive = [n for n in dense_order if best_bm25[n] > 0]
            for r, n in enumerate(sorted(positive, key=lambda n: best_bm25[n], reverse=True), start=1):
                bm25_rank[n] = r

        hits: List[ToolSearchHit] = []
        for name in dense_order:
            score, doc_idx = best_dense[name]
            fused = 1.0 / (self.rrf_k + dense_rank[name])
            if name in bm25_rank:
                fused += 1.0 / (self.rrf_k + bm25_rank[name])
            hits.append(
                ToolSearchHit(
                    tool_name=name,
                    domain=self._doc_domains[doc_idx],
                    score=score,
                    matched_text=self._doc_texts[doc_idx],
                    source=self._doc_sources[doc_idx],
                    bm25=float(best_bm25.get(name, 0.0)),
                    dense_rank=dense_rank[name],
                    bm25_rank=bm25_rank.get(name, 0),
                    fused=fused,
                )
            )
        return hits

    def select_candidates(
        self, scored: List[ToolSearchHit], apply_min_score: bool = True
    ) -> List[ToolSearchHit]:
        """
        Eşik ve margin uygular; hibrit modda RRF sırasına göre döndürür.
        apply_min_score=False yalnızca selection_mode="agent" için geçerlidir: skor ne olursa
        olsun ilk agent_top_k aday döner.
        """
        if not scored:
            return []

        if self.selection_mode == "agent":
            # Ajan seçeceği için margin uygulanmaz: min_score'u geçen ilk k aday.
            # (Recall@3 iki sette de %100 çıktı; margin doğru adayı kesebilirdi.)
            eligible = [h for h in scored if not apply_min_score or h.score >= self.min_score]
            if self.use_hybrid:
                eligible.sort(key=lambda h: h.fused, reverse=True)
            return eligible[: self.agent_top_k]

        top_dense = scored[0].score
        cutoff = max(self.min_score, top_dense - self.score_margin)
        dense_ok = top_dense >= self.min_score

        if not self.use_hybrid:
            if not dense_ok:
                return []
            return [h for h in scored if h.score >= cutoff][: self.k_per_subquery]

        # Hibrit: dense eşiğini geçenler + güçlü BM25 adayları (dense tabanı
        # biraz gevşetilmiş; BM25 tek başına alakasız bir aracı sokamaz).
        lexical_floor = self.min_score - self.score_margin
        eligible = [
            h for h in scored
            if (dense_ok and h.score >= cutoff)
            or (0 < h.bm25_rank <= self.bm25_top_n and h.score >= lexical_floor)
        ]
        eligible.sort(key=lambda h: h.fused, reverse=True)
        return eligible[: self.k_per_subquery]

    def can_auto_lock(self, hits: List[ToolSearchHit]) -> bool:
        """
        En iyi aday belirgin biçimde öndeyse LLM çağırmadan kilitler.
        Hibrit modda ayrıca BM25'in itirazı olmamalı.
        """
        if not hits:
            return False
        if len(hits) == 1:
            return True

        first = hits[0]
        best_other = max(h.score for h in hits[1:])
        if first.score - best_other < self.auto_lock_margin:
            return False

        if self.use_hybrid:
            any_lexical = any(h.bm25_rank for h in hits)
            if any_lexical and first.bm25_rank != 1:
                return False
        return True

    def _search_one(
        self,
        query_vector: np.ndarray,
        sub_query: str,
        domain: Optional[str],
        cross_domain_fallback: bool = True,
        apply_min_score: bool = True,
    ) -> QueryResolution:
        """
        Domain-öncelikli arama + global yedek. Domain'de hiç aday yoksa global sonuçlar döner.
        cross_domain_fallback=True ise domain'de aday olsa bile başka domain'in en iyi adayı
        cross_domain_margin kadar öndeyse de global sonuçlar döner; False ise domain adayları kalır.
        apply_min_score=False: domain verildiyse alandaki ilk agent_top_k aday skora bakılmadan
        döner (alanı planlayıcı seçti; uygunluğa ajan karar verir). Global aramada alanı seçen
        kimse olmadığı için eşik hep uygulanır.
        """
        if not domain:
            hits = self.select_candidates(self.score_tools(query_vector, sub_query))
            return QueryResolution(query=sub_query, hits=hits, searched_scope="global",
                                   global_top=hits[0] if hits else None)

        domain_hits = self.select_candidates(
            self.score_tools(query_vector, sub_query, domain=domain),
            **({} if apply_min_score else {"apply_min_score": False}),
        )
        global_hits = self.select_candidates(self.score_tools(query_vector, sub_query))

        use_global = False
        if not domain_hits and global_hits:
            use_global = True
        elif cross_domain_fallback and domain_hits and global_hits:
            g_top = global_hits[0]
            if (
                g_top.domain != domain
                and g_top.score - domain_hits[0].score >= self.cross_domain_margin
            ):
                use_global = True

        tops = dict(domain_top=domain_hits[0] if domain_hits else None,
                    global_top=global_hits[0] if global_hits else None)
        if use_global:
            return QueryResolution(
                query=sub_query, hits=global_hits,
                searched_scope="global", used_global_fallback=True, **tops,
            )
        return QueryResolution(query=sub_query, hits=domain_hits, searched_scope=domain, **tops)

    # --------------------------------------------------------------- reranker

    def _build_reranker_prompt(
        self,
        task_instruction: str,
        ambiguous: List[Tuple[int, QueryResolution]],
    ) -> str:
        blocks: List[str] = []
        for query_index, res in ambiguous:
            lines = []
            for hit in res.hits:
                tool = ALL_TOOLS[hit.tool_name]
                lines.append(
                    f"- Araç adı: {hit.tool_name}\n"
                    f"  Domain: {hit.domain}\n"
                    f"  Açıklama: {tool.description}\n"
                    f"  Parametreler: {', '.join(getattr(tool, 'args', {}) or {}) or '-'}\n"
                    f"  Eşleşen indeks metni: {hit.matched_text}\n"
                    f"  Benzerlik skoru: {hit.score:.4f}"
                )
            blocks.append(
                f"{query_index}. Alt sorgu:\n{res.query}\n\nAday araçlar:\n" + "\n".join(lines)
            )

        if self.reranker_mode == "text":
            numbers = ", ".join(str(i) for i, _ in ambiguous)
            output_rules = (
                "4. Hiçbir aday alt sorguyu gerçekten karşılamıyorsa araç adı yerine YOK yaz.\n\n"
                "ÇIKTI BİÇİMİ (başka hiçbir açıklama yazma):\n"
                f"Şu numaraların her biri için tek satır yaz: {numbers}\n"
                "<numara>: <araç_adı>\n"
                "Örnek:\n"
                f"{ambiguous[0][0]}: {ambiguous[0][1].hits[0].tool_name}"
            )
        else:
            output_rules = (
                "4. Hiçbir aday alt sorguyu gerçekten karşılamıyorsa tool_name alanını null bırak.\n"
                "5. Her alt sorgu için tam olarak bir kayıt döndür; query_index değerini alt\n"
                "   sorgunun başındaki numaradan al."
            )

        return f"""
Sen kurumsal bir araç yönlendirme ve yeniden sıralama sistemisin.

ANA GÖREV (yalnızca bağlam için):
{task_instruction}

Aşağıdaki her alt sorgu için, alt sorguyu GERÇEKTEN gerçekleştiren tek bir
aracı seç.

KURALLAR:
1. Yalnızca ilgili alt sorgunun aday listesindeki bir aracı seç; adı birebir yaz.
2. Anahtar kelime benzerliğine değil, aracın gerçek işlevine bak. Açıklamadaki
   "Not:" satırları aracın hangi işler için KULLANILMADIĞINI söyler; bunlara uy.
3. Sorgu bilgi istiyorsa bilgi getiren aracı, işlem istiyorsa işlem yapan aracı seç.
{output_rules}

ALT SORGULAR VE ADAYLAR:

{chr(10).join(blocks)}
""".strip()

    @staticmethod
    def _content_to_text(content: Any) -> str:
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            content = "\n".join(parts)
        text = str(content or "")
        text = re.sub(r"<think\b[^>]*>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"^.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        return text

    _NONE_WORDS = {"yok", "none", "null", "hiçbiri", "hicbiri", "-"}

    @classmethod
    def _parse_text_selections(
        cls,
        content: Any,
        ambiguous: List[Tuple[int, "QueryResolution"]],
    ) -> List[ToolSelection]:
        """
        "1: get_leave_balance" / "3: YOK" satırlarını ayrıştırır.
        Numara atlanmışsa ve tek belirsiz sorgu varsa, metinde geçen ilk
        aday adını kabul eder. Geçersiz isimler sonraki adımda elenir.
        """
        text = cls._content_to_text(content)
        selections: Dict[int, ToolSelection] = {}

        for line in text.splitlines():
            m = re.match(r"^\s*[-*]?\s*(\d+)\s*[:.)=-]+\s*`?([\wığüşöçİĞÜŞÖÇ-]+)`?", line)
            if not m:
                continue
            idx, name = int(m.group(1)), m.group(2).strip()
            if idx in selections:
                continue
            tool_name = None if name.casefold() in cls._NONE_WORDS else name
            selections[idx] = ToolSelection(query_index=idx, tool_name=tool_name)

        if len(ambiguous) == 1 and ambiguous[0][0] not in selections:
            idx, res = ambiguous[0]
            found = [(text.find(h.tool_name), h.tool_name) for h in res.hits if h.tool_name in text]
            if found:
                selections[idx] = ToolSelection(query_index=idx, tool_name=min(found)[1])
            elif any(w in text.casefold().split() for w in ("yok", "none", "null")):
                selections[idx] = ToolSelection(query_index=idx, tool_name=None)

        return list(selections.values())

    async def _resolve_candidates(
        self,
        task_instruction: str,
        resolutions: List[QueryResolution],
    ) -> bool:
        """
        Her QueryResolution için selected_tool ve mode alanlarını doldurur.
        LLM kullanıldıysa True döner.
        """
        ambiguous: List[Tuple[int, QueryResolution]] = []

        for query_index, res in enumerate(resolutions, start=1):
            if not res.hits:
                continue
            if self.can_auto_lock(res.hits):
                res.selected_tool = res.hits[0].tool_name
                res.mode = "auto_lock"
            else:
                ambiguous.append((query_index, res))

        if not ambiguous:
            return False

        if not self.use_reranker or self.selector_llm is None:
            # Reranker kapalıysa belirsiz sorgularda en iyi adayı al.
            for _, res in ambiguous:
                res.selected_tool = res.hits[0].tool_name
                res.mode = "no_reranker"
            return False

        prompt = self._build_reranker_prompt(task_instruction, ambiguous)

        try:
            result = await llm_trace.call("reranker", self.selector_llm, prompt, self.reranker_timeout)
            if isinstance(result, SelectedTools):
                selections = list(result.selections)
            elif result is None:
                selections = []
            else:
                content = getattr(result, "content", result)
                selections = self._parse_text_selections(content, ambiguous)
        except Exception as exc:
            timed_out = isinstance(exc, (asyncio.TimeoutError, TimeoutError))
            llm_trace.mark_problem("reranker", f"{type(exc).__name__}: {exc}")
            if timed_out:
                logger.warning(
                    f" [Tool RAG | LLM Seçici] {self.reranker_timeout:.0f} sn içinde yanıt "
                    f"gelmedi; en iyi vektör adayları kullanılıyor."
                )
            else:
                logger.warning(f" [Tool RAG | LLM Seçici Hatası] {type(exc).__name__}: {exc}")
            for _, res in ambiguous:
                res.selected_tool = res.hits[0].tool_name
                # reranker_timeout / reranker_error: LLM yanıt vermedi; seçim vektör adayından.
                # (reranker_fallback ise LLM yanıt verdi ama geçerli bir seçim yapmadı.)
                res.mode = "reranker_timeout" if timed_out else "reranker_error"
            return False

        by_index: Dict[int, ToolSelection] = {}
        for sel in selections:
            by_index.setdefault(sel.query_index, sel)

        for query_index, res in ambiguous:
            sel = by_index.get(query_index)
            valid = {h.tool_name for h in res.hits}

            if sel is None:
                # LLM bu alt sorguyu atladı -> sessizce düşürme, en iyi aday.
                res.selected_tool = res.hits[0].tool_name
                res.mode = "reranker_fallback"
            elif sel.tool_name is None:
                # LLM bilinçli olarak "hiçbiri uygun değil" dedi.
                res.selected_tool = None
                res.mode = "reranker"
            elif sel.tool_name in valid:
                res.selected_tool = sel.tool_name
                res.mode = "reranker"
            else:
                # Aday listesinde olmayan (uydurma) isim.
                res.selected_tool = res.hits[0].tool_name
                res.mode = "reranker_fallback"

        return True

    # ------------------------------------------------------------- public API

    @staticmethod
    def _normalize_queries(
        task_instruction: str,
        search_queries: Optional[List[str]],
    ) -> List[str]:
        """Boş sorguları temizler ve tekrarları kaldırır."""
        normalized: List[str] = []
        seen: Set[str] = set()
        for query in search_queries or [task_instruction]:
            cleaned = (query or "").strip()
            if not cleaned:
                continue
            key = cleaned.casefold()
            if key in seen:
                continue
            seen.add(key)
            normalized.append(cleaned)
        if not normalized and task_instruction.strip():
            normalized.append(task_instruction.strip())
        return normalized

    async def retrieve(
        self,
        task_instruction: str,
        search_queries: Optional[List[str]] = None,
        domain: Optional[str] = None,
        cross_domain_fallback: bool = True,
        apply_min_score: bool = True,
    ) -> ToolRetrievalResult:
        """
        domain verilirse domain-öncelikli, verilmezse global arama yapar.
        cross_domain_fallback, apply_min_score: bkz. _search_one.
        """
        queries = self._normalize_queries(task_instruction, search_queries)
        if not queries:
            return ToolRetrievalResult(requested_domain=domain)

        query_vectors = await self._embed_queries(queries)

        resolutions = [
            self._search_one(query_vectors[i], q, domain, cross_domain_fallback, apply_min_score)
            for i, q in enumerate(queries)
        ]

        selected_score: Dict[str, float] = {}

        if self.selection_mode == "agent":
            used_llm = False
            for res in resolutions:
                res.candidates = [h.tool_name for h in res.hits]
                res.mode = "agent_candidates" if res.hits else "none"
                for h in res.hits:
                    selected_score[h.tool_name] = max(selected_score.get(h.tool_name, 0.0), h.score)
        else:
            used_llm = await self._resolve_candidates(task_instruction, resolutions)
            # Seçilen araçların skoru: kendi alt sorgusundaki dense skoru.
            for res in resolutions:
                if not res.selected_tool:
                    continue
                score = next((h.score for h in res.hits if h.tool_name == res.selected_tool), 0.0)
                selected_score[res.selected_tool] = max(selected_score.get(res.selected_tool, 0.0), score)

        # Skora göre sırala, sonra kes (alfabetik kesim en alakalı aracı atabiliyordu).
        final_names = sorted(selected_score, key=lambda n: selected_score[n], reverse=True)
        dropped = final_names[self.max_selected_tools:]
        final_names = final_names[: self.max_selected_tools]
        if dropped:
            logger.warning(f" [Tool RAG] max_selected_tools sınırı nedeniyle atlanan araçlar: {dropped}")

        selected_tools = [ALL_TOOLS[n] for n in final_names]
        confidence = (
            sum(selected_score[n] for n in final_names) / len(final_names)
            if final_names else 0.0
        )

        selected_hits = [
            h for res in resolutions for h in res.hits
            if h.tool_name in final_names
            and (self.selection_mode == "agent" or h.tool_name == res.selected_tool)
        ]

        result = ToolRetrievalResult(
            tools=selected_tools,
            hits=selected_hits,
            used_llm=used_llm,
            confidence=confidence,
            query_candidates={res.query: res.hits for res in resolutions},
            resolutions=resolutions,
            requested_domain=domain,
        )

        details = [f"{n}[{TOOL_DOMAINS.get(n, '?')}]" for n in final_names]
        modes = ", ".join(
            f"{r.query!r}->{r.candidates if self.selection_mode == 'agent' else r.selected_tool}({r.mode})"
            for r in resolutions
        )
        logger.info(
            f" [Tool RAG | kapsam={domain or 'global'} | {self.tool_count} tool -> "
            f"{len(selected_tools)} tool | confidence={confidence:.4f}] Seçilen: {details}"
        )
        logger.debug(f" [Tool RAG] Alt sorgu çözümleri: {modes}")
        if result.fallback_queries:
            logger.info(
                f" [Tool RAG] '{domain}' içinde uygun araç bulunamayan alt sorgular "
                f"global aramaya düştü: {result.fallback_queries}"
            )
        return result

    async def retrieve_for_agent(
        self,
        domain: str,
        task_instruction: str,
        search_queries: List[str],
        enforce_agent_domain: bool = False,
    ) -> List[BaseTool]:
        """
        Geriye uyumluluk. Artık domain-öncelikli arama yapar;
        enforce_agent_domain=True ise global yedekten gelen araçlar atılır.
        """
        result = await self.retrieve(task_instruction, search_queries, domain=domain)
        if not enforce_agent_domain:
            return result.tools
        return [t for t in result.tools if TOOL_DOMAINS.get(t.name) == domain]
