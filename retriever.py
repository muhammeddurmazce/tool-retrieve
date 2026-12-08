import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

from langchain_core.documents import Document
from langchain_core.tools import BaseTool
from langchain_core.vectorstores import InMemoryVectorStore

from config import get_embeddings, get_router_llm
from tools_pool import (
    ALL_TOOLS,
    TOOL_DOMAINS,
    build_tool_documents_by_domain,
)


class ToolSelection(BaseModel):
    """
    Tek bir alt sorgu için LLM seçicisinin verdiği karar.
    """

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

    reason: str = Field(
        default="",
        description="Seçimin kısa gerekçesi.",
    )


class SelectedTools(BaseModel):
    """
    LLM reranker'ın yapılandırılmış çıktısı.
    """

    selections: List[ToolSelection] = Field(
        default_factory=list,
        description="Her belirsiz alt sorgu için yapılan araç seçimi.",
    )


@dataclass(frozen=True)
class ToolSearchHit:
    """
    Vektör aramasından gelen tekilleştirilmiş tool adayı.
    """

    tool_name: str
    domain: str
    score: float
    matched_text: str
    source: str


@dataclass
class ToolRetrievalResult:
    """
    Global Tool RAG işleminin ayrıntılı sonucu.
    """

    tools: List[BaseTool] = field(default_factory=list)
    hits: List[ToolSearchHit] = field(default_factory=list)
    used_llm: bool = False
    confidence: float = 0.0
    query_candidates: Dict[str, List[ToolSearchHit]] = field(
        default_factory=dict
    )

    @property
    def tool_names(self) -> List[str]:
        return [tool.name for tool in self.tools]

    @property
    def domains(self) -> List[str]:
        return sorted(
            {
                TOOL_DOMAINS[name]
                for name in self.tool_names
                if name in TOOL_DOMAINS
            }
        )


class DomainToolRetriever:
    """
    Geriye uyumluluk nedeniyle sınıf adı DomainToolRetriever olarak bırakıldı.

    Ancak bu sınıf artık domain bazında izole arama yapmaz.
    Bütün araçları tek global Multi-Vector indeksine ekler ve tüm tool'lar
    arasında arama yapar.

    Akış:

    1. Her tool'un açıklaması ve örnekleri global indekse eklenir.
    2. Her alt sorgu için bütün tool'lar arasında arama yapılır.
    3. Aynı tool'a ait farklı vektörler tekilleştirilir.
    4. Minimum skor ve dinamik margin uygulanır.
    5. Birden fazla aday varsa LLM reranker seçim yapar.
    6. Seçilen tool'lar domain fark etmeksizin döndürülür.

    Not:
    InMemoryVectorStore skor davranışı embedding sağlayıcısına göre
    değişebileceği için min_score değeri test verisiyle kalibre edilmelidir.
    """

    def __init__(
        self,
        k_per_subquery: int = 5,
        fetch_k: int = 50,
        score_margin: float = 0.10,
        min_score: float = 0.50,
        embed_batch_size: int = 64,
        use_reranker: bool = True,
        max_selected_tools: int = 8,
        auto_lock_margin: float = 0.08,
    ):
        self.k_per_subquery = k_per_subquery
        self.fetch_k = fetch_k
        self.score_margin = score_margin
        self.min_score = min_score
        self.use_reranker = use_reranker
        self.max_selected_tools = max_selected_tools
        self.auto_lock_margin = auto_lock_margin

        embeddings = get_embeddings()

        docs_by_domain = build_tool_documents_by_domain()

        all_documents: List[Document] = []

        for domain, documents in docs_by_domain.items():
            for document in documents:
                metadata = dict(document.metadata)

                metadata["domain"] = (
                    metadata.get("domain")
                    or domain
                )

                all_documents.append(
                    Document(
                        page_content=document.page_content,
                        metadata=metadata,
                    )
                )

        self.vector_store = InMemoryVectorStore(
            embedding=embeddings
        )

        print("[Global Tool RAG] Global araç indeksi hazırlanıyor...")

        for index in range(
            0,
            len(all_documents),
            embed_batch_size,
        ):
            batch = all_documents[
                index:index + embed_batch_size
            ]

            self.vector_store.add_documents(batch)

        self.vector_count = len(all_documents)
        self.tool_count = len(ALL_TOOLS)

        print(
            f" - {self.tool_count} tool / "
            f"{self.vector_count} vektör global olarak indekslendi"
        )

        self.selector_llm = (
            get_router_llm()
            .with_structured_output(SelectedTools)
        )

    @staticmethod
    def _normalize_queries(
        task_instruction: str,
        search_queries: Optional[List[str]],
    ) -> List[str]:
        """
        Boş sorguları temizler ve tekrarları kaldırır.
        """

        source_queries = search_queries or [task_instruction]

        normalized: List[str] = []
        seen: Set[str] = set()

        for query in source_queries:
            if not query:
                continue

            cleaned = query.strip()

            if not cleaned:
                continue

            normalized_key = cleaned.casefold()

            if normalized_key in seen:
                continue

            seen.add(normalized_key)
            normalized.append(cleaned)

        if not normalized and task_instruction.strip():
            normalized.append(task_instruction.strip())

        return normalized

    @staticmethod
    def _format_query(
        sub_query: str,
        task_instruction: str,
    ) -> str:
        """
        Embedding modeline verilecek retrieval sorgusunu oluşturur.
        """

        return (
            "Instruct: Kullanıcının isteğini gerçekten yerine getiren "
            "en uygun kurumsal aracı bul. Benzer kelimeler içeren fakat "
            "farklı işlem yapan araçları seçme. Aylık maaş bordrosu, "
            "maaş avansı, banka maaş yazısı ve maaş IBAN değişikliği "
            "birbirinden farklı işlemlerdir.\n"
            f"Ana görev: {task_instruction}\n"
            f"Alt görev: {sub_query}"
        )

    async def search_subquery(
        self,
        sub_query: str,
        task_instruction: str,
        max_k: Optional[int] = None,
    ) -> List[ToolSearchHit]:
        """
        Bütün tool'lar arasında global vektör araması yapar.

        Her tool için yalnızca en yüksek skorlu vektör tutulur.
        Daha sonra minimum skor ve dinamik margin uygulanır.
        """

        limit = max_k or self.k_per_subquery

        formatted_query = self._format_query(
            sub_query=sub_query,
            task_instruction=task_instruction,
        )

        raw_hits = (
            await self.vector_store
            .asimilarity_search_with_score(
                formatted_query,
                k=min(
                    self.fetch_k,
                    self.vector_count,
                ),
            )
        )

        best_per_tool: Dict[str, ToolSearchHit] = {}

        for document, score in raw_hits:
            tool_name = document.metadata.get("tool_name")

            if not tool_name:
                continue

            if tool_name not in ALL_TOOLS:
                continue

            domain = TOOL_DOMAINS.get(
                tool_name,
                document.metadata.get("domain", "unknown"),
            )

            hit = ToolSearchHit(
                tool_name=tool_name,
                domain=domain,
                score=float(score),
                matched_text=document.page_content,
                source=document.metadata.get(
                    "source",
                    "unknown",
                ),
            )

            current = best_per_tool.get(tool_name)

            if current is None or hit.score > current.score:
                best_per_tool[tool_name] = hit

        ranked = sorted(
            best_per_tool.values(),
            key=lambda item: item.score,
            reverse=True,
        )

        if not ranked:
            return []

        top_score = ranked[0].score

        if top_score < self.min_score:
            return []

        cutoff = max(
            self.min_score,
            top_score - self.score_margin,
        )

        filtered = [
            hit
            for hit in ranked
            if hit.score >= cutoff
        ]

        return filtered[:limit]

    def _can_auto_lock(
        self,
        hits: List[ToolSearchHit],
    ) -> bool:
        """
        En iyi aday, ikinci adaydan belirgin biçimde üstünse LLM çağırmadan
        doğrudan kilitlenmesine izin verir.
        """

        if not hits:
            return False

        if len(hits) == 1:
            return True

        first_score = hits[0].score
        second_score = hits[1].score

        return (
            first_score - second_score
            >= self.auto_lock_margin
        )

    async def _resolve_candidates(
        self,
        task_instruction: str,
        queries: List[str],
        subquery_hits: Dict[str, List[ToolSearchHit]],
    ) -> Tuple[List[str], bool]:
        """
        Güçlü tek adayları otomatik seçer.

        Belirsiz adayları domain fark etmeksizin LLM reranker'a gönderir.
        """

        locked_tools: Set[str] = set()

        ambiguous_queries: List[
            Tuple[int, str, List[ToolSearchHit]]
        ] = []

        for query_index, query in enumerate(
            queries,
            start=1,
        ):
            hits = subquery_hits.get(query, [])

            if not hits:
                continue

            if self._can_auto_lock(hits):
                locked_tools.add(hits[0].tool_name)
            else:
                ambiguous_queries.append(
                    (query_index, query, hits)
                )

        if not ambiguous_queries:
            return (
                sorted(locked_tools)[
                    :self.max_selected_tools
                ],
                False,
            )

        if not self.use_reranker:
            all_names: Set[str] = set(locked_tools)

            for _, _, hits in ambiguous_queries:
                all_names.update(
                    hit.tool_name
                    for hit in hits
                )

            return (
                sorted(all_names)[
                    :self.max_selected_tools
                ],
                False,
            )

        blocks: List[str] = []

        valid_by_index: Dict[int, Set[str]] = {}

        for query_index, query, hits in ambiguous_queries:
            valid_by_index[query_index] = {
                hit.tool_name
                for hit in hits
            }

            candidate_lines: List[str] = []

            for hit in hits:
                tool = ALL_TOOLS[hit.tool_name]

                candidate_lines.append(
                    f"- Araç adı: {hit.tool_name}\n"
                    f"  Domain: {hit.domain}\n"
                    f"  Açıklama: {tool.description}\n"
                    f"  Eşleşen indeks metni: {hit.matched_text}\n"
                    f"  Kaynak türü: {hit.source}\n"
                    f"  Benzerlik skoru: {hit.score:.4f}"
                )

            blocks.append(
                f"{query_index}. Alt sorgu:\n"
                f"{query}\n\n"
                f"Aday araçlar:\n"
                + "\n".join(candidate_lines)
            )

        blocks_text = "\n\n".join(blocks)

        prompt = f"""
Sen kurumsal bir araç yönlendirme ve yeniden sıralama sistemisin.

ANA GÖREV:
{task_instruction}

Aşağıda alt sorgular ve bütün iş alanlarından getirilen aday araçlar
bulunmaktadır.

Her alt sorgu için görevi gerçekten gerçekleştiren en uygun aracı seç.

ZORUNLU KURALLAR:

1. Yalnızca ilgili alt sorgunun aday listesinde bulunan bir araç seç.
2. Araç adını birebir döndür.
3. Anahtar kelime benzerliğine göre değil, aracın gerçek işlevine göre seç.
4. Aylık maaş, net maaş veya bordro sorgusu için:
   get_monthly_payroll kullanılır.
5. Banka için resmi maaş veya gelir yazısı için:
   generate_bank_salary_letter kullanılır.
6. Maaş avansı için:
   request_salary_advance kullanılır.
7. Maaşın yatacağı banka IBAN'ını değiştirmek için:
   update_bank_iban kullanılır.
8. Yıllık izin bakiyesi için:
   get_leave_balance kullanılır.
9. Yıllık izin oluşturmak için:
   create_leave_request kullanılır.
10. Ofis dışı otomatik e-posta yanıtı için:
    set_out_of_office kullanılır.
11. Adayların hiçbiri alt görevi gerçekten yerine getirmiyorsa
    tool_name alanını null döndür.
12. Her belirsiz alt sorgu için tam olarak bir ToolSelection kaydı döndür.
13. query_index değerini alt sorgunun başındaki numaradan al.

ALT SORGULAR VE ADAYLAR:

{blocks_text}
""".strip()

        try:
            result = await self.selector_llm.ainvoke(prompt)
        except Exception as exc:
            print(
                " [Global Tool RAG | LLM Seçici Hatası] "
                f"{exc}"
            )

            # Reranker hata verirse adayların tamamını bağlamak yerine
            # her sorgunun yalnızca en iyi vektör adayını seç.
            fallback_names: Set[str] = set(locked_tools)

            for _, _, hits in ambiguous_queries:
                if hits:
                    fallback_names.add(
                        hits[0].tool_name
                    )

            return (
                sorted(fallback_names)[
                    :self.max_selected_tools
                ],
                False,
            )

        selected_names: Set[str] = set(locked_tools)

        for selection in result.selections:
            selected_tool = selection.tool_name

            if not selected_tool:
                continue

            valid_names = valid_by_index.get(
                selection.query_index,
                set(),
            )

            if (
                selected_tool in valid_names
                and selected_tool in ALL_TOOLS
            ):
                selected_names.add(selected_tool)

        return (
            sorted(selected_names)[
                :self.max_selected_tools
            ],
            True,
        )

    @staticmethod
    def _calculate_confidence(
        selected_names: List[str],
        subquery_hits: Dict[str, List[ToolSearchHit]],
    ) -> float:
        """
        Seçilen araçların en yüksek retrieval skorlarının ortalamasını
        hesaplar.

        Bu değer doğruluk olasılığı değildir. İzleme ve eşik kalibrasyonu
        için kullanılan yaklaşık bir retrieval güven değeridir.
        """

        selected_scores: List[float] = []

        for selected_name in selected_names:
            matching_scores = [
                hit.score
                for hits in subquery_hits.values()
                for hit in hits
                if hit.tool_name == selected_name
            ]

            if matching_scores:
                selected_scores.append(
                    max(matching_scores)
                )

        if not selected_scores:
            return 0.0

        return (
            sum(selected_scores)
            / len(selected_scores)
        )

    async def retrieve(
        self,
        task_instruction: str,
        search_queries: Optional[List[str]] = None,
    ) -> ToolRetrievalResult:
        """
        Tüm tool havuzunda global arama yapar ve ayrıntılı sonuç döndürür.
        """

        queries = self._normalize_queries(
            task_instruction=task_instruction,
            search_queries=search_queries,
        )

        search_results = await asyncio.gather(
            *[
                self.search_subquery(
                    sub_query=query,
                    task_instruction=task_instruction,
                )
                for query in queries
            ]
        )

        subquery_hits: Dict[
            str,
            List[ToolSearchHit],
        ] = {
            query: hits
            for query, hits in zip(
                queries,
                search_results,
            )
        }

        final_names, used_llm = (
            await self._resolve_candidates(
                task_instruction=task_instruction,
                queries=queries,
                subquery_hits=subquery_hits,
            )
        )

        selected_tools = [
            ALL_TOOLS[name]
            for name in final_names
            if name in ALL_TOOLS
        ]

        selected_hits: List[ToolSearchHit] = []
        seen_hits: Set[
            Tuple[str, str, str]
        ] = set()

        for query, hits in subquery_hits.items():
            for hit in hits:
                if hit.tool_name not in final_names:
                    continue

                key = (
                    query,
                    hit.tool_name,
                    hit.matched_text,
                )

                if key in seen_hits:
                    continue

                seen_hits.add(key)
                selected_hits.append(hit)

        confidence = self._calculate_confidence(
            selected_names=final_names,
            subquery_hits=subquery_hits,
        )

        selected_details = [
            (
                f"{tool.name}"
                f"[{TOOL_DOMAINS.get(tool.name, 'unknown')}]"
            )
            for tool in selected_tools
        ]

        mode = (
            "Global + LLM Seçici"
            if used_llm
            else "Global Doğrudan Seçim"
        )

        print(
            f" [Global Tool RAG | "
            f"{self.tool_count} tool -> "
            f"{len(selected_tools)} tool | "
            f"{mode} | "
            f"confidence={confidence:.4f}] "
            f"Seçilen: {selected_details}"
        )

        return ToolRetrievalResult(
            tools=selected_tools,
            hits=selected_hits,
            used_llm=used_llm,
            confidence=confidence,
            query_candidates=subquery_hits,
        )

    async def retrieve_for_agent(
        self,
        domain: str,
        task_instruction: str,
        search_queries: List[str],
        enforce_agent_domain: bool = False,
    ) -> List[BaseTool]:
        """
        Mevcut SpecializedAgent arayüzüyle geriye uyumluluk sağlar.

        Varsayılan davranış:
        - Bütün domain'lerde arama yapar.
        - Seçilen araçları domain fark etmeksizin döndürür.

        enforce_agent_domain=True verilirse yalnızca ajanın kendi domain'ine
        ait araçlar döndürülür.

        domain parametresi mevcut çağrıları bozmamak için korunmuştur.
        """

        result = await self.retrieve(
            task_instruction=task_instruction,
            search_queries=search_queries,
        )

        if not enforce_agent_domain:
            return result.tools

        return [
            tool
            for tool in result.tools
            if TOOL_DOMAINS.get(tool.name) == domain
        ]
