import asyncio
import re

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool

from config import get_main_llm
from retriever import DomainToolRetriever
from tools_pool import (
    ALL_TOOLS,
    TOOL_DOMAINS,
)


# Gerçek sistemi değiştirmeyen araçlar.
READ_ONLY_TOOLS: Set[str] = {
    # HR
    "get_monthly_payroll",
    "get_leave_balance",
    "get_team_leave_calendar",
    "get_bonus_history",
    "get_shift_schedule",
    "get_performance_review",
    "get_health_insurance_details",
    "get_promotion_history",
    "get_hr_policy_document",

    # Mail
    "search_emails",
    "list_email_attachments",
    "get_unread_emails_summary",

    # Finance
    "get_annual_tax_certificate",
    "get_purchase_order_status",
    "get_department_budget_report",
    "get_meal_card_balance",
    "get_pension_contributions",
    "get_expense_reimbursement_status",
    "get_corporate_card_statement",
    "get_accounting_fx_rates",

    # IT
    "get_assigned_it_assets",
    "get_it_ticket_status",

    # Office
    "get_cafeteria_menu",
    "get_shuttle_schedule",
    "get_branch_office_directory",
}


def clean_thinking(content: Any) -> str:
    """
    Modelin iç muhakeme bloklarını temizler.

    LangChain sağlayıcısına göre içerik string veya content block listesi
    olabileceği için her iki biçimi de destekler.
    """

    if content is None:
        return ""

    if isinstance(content, list):
        text_parts: List[str] = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
                continue

            if isinstance(block, dict):
                block_type = block.get("type")

                if block_type == "text":
                    text_parts.append(
                        str(block.get("text", ""))
                    )

        text = "\n".join(text_parts)
    else:
        text = str(content)

    text = re.sub(
        r"<think\b[^>]*>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    return text.strip()


@dataclass
class ToolExecutionRecord:
    """
    Tek bir tool çağrısının yürütme kaydı.
    """

    tool_name: str
    success: bool
    output: str = ""
    error: Optional[str] = None


@dataclass
class AgentExecutionResult:
    """
    Özelleşmiş ajanın orchestrator'a döndürdüğü standart sonuç.
    """

    task_id: str
    agent_id: str
    agent_title: str
    task_instruction: str
    success: bool
    output: str

    bound_tools: List[str] = field(
        default_factory=list
    )

    executed_tools: List[str] = field(
        default_factory=list
    )

    successful_tools: List[str] = field(
        default_factory=list
    )

    failed_tools: List[str] = field(
        default_factory=list
    )

    selected_tool_domains: List[str] = field(
        default_factory=list
    )

    execution_records: List[
        ToolExecutionRecord
    ] = field(
        default_factory=list
    )

    error_code: Optional[str] = None
    error: Optional[str] = None


class SpecializedAgent:
    """
    Kurumsal bir görevi, global Tool RAG tarafından seçilmiş araçlarla
    gerçekleştiren ReAct ajanı.

    Ajanın domain bilgisi uzmanlık promptu ve kayıt amacıyla korunur.

    Global retrieval kullanıldığı için seçilen aracın domain'i farklı
    olabilir. En doğru mimari, orchestrator'ın seçilen tool domain'ine
    göre ajanı yeniden yönlendirmesidir. Bu sınıf mevcut mimariyle
    uyumluluk için farklı domain tool'unu da çalıştırabilir.
    """

    def __init__(
        self,
        agent_id: str,
        domain: str,
        title: str,
        expertise_rules: str,
        max_iterations: int = 5,
    ):
        self.agent_id = agent_id
        self.domain = domain
        self.title = title
        self.expertise_rules = expertise_rules
        self.max_iterations = max_iterations
        self.llm = get_main_llm()

    @staticmethod
    def _is_read_only_tool(
        tool_name: str,
    ) -> bool:
        return tool_name in READ_ONLY_TOOLS

    async def _execute_tool_call(
        self,
        tool_call: dict,
        allowed_tool_names: Set[str],
    ) -> Tuple[
        ToolMessage,
        ToolExecutionRecord,
    ]:
        """
        Tek bir tool çağrısını allowlist kontrolüyle çalıştırır.
        """

        tool_name = tool_call.get("name", "")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id", "")

        print(
            f" -> [{self.title} | Action] "
            f"{tool_name}({tool_args})"
        )

        if tool_name not in allowed_tool_names:
            error_text = (
                f"Yetkisiz araç çağrısı reddedildi: "
                f"'{tool_name}'."
            )

            print(
                f" <- [{self.title} | Hata] "
                f"{error_text}"
            )

            return (
                ToolMessage(
                    content=error_text,
                    tool_call_id=tool_call_id,
                ),
                ToolExecutionRecord(
                    tool_name=tool_name,
                    success=False,
                    error=error_text,
                ),
            )

        tool_fn = ALL_TOOLS.get(tool_name)

        if tool_fn is None:
            error_text = (
                f"'{tool_name}' aracı ALL_TOOLS "
                f"kaydında bulunamadı."
            )

            print(
                f" <- [{self.title} | Hata] "
                f"{error_text}"
            )

            return (
                ToolMessage(
                    content=error_text,
                    tool_call_id=tool_call_id,
                ),
                ToolExecutionRecord(
                    tool_name=tool_name,
                    success=False,
                    error=error_text,
                ),
            )

        try:
            result = await tool_fn.ainvoke(tool_args)
            result_text = str(result)

            print(
                f" <- [{self.title} | Observation] "
                f"{result_text}"
            )

            return (
                ToolMessage(
                    content=result_text,
                    tool_call_id=tool_call_id,
                ),
                ToolExecutionRecord(
                    tool_name=tool_name,
                    success=True,
                    output=result_text,
                ),
            )

        except Exception as exc:
            error_text = (
                f"Araç çalıştırma hatası "
                f"({tool_name}): {exc}"
            )

            print(
                f" <- [{self.title} | Hata] "
                f"{error_text}"
            )

            return (
                ToolMessage(
                    content=error_text,
                    tool_call_id=tool_call_id,
                ),
                ToolExecutionRecord(
                    tool_name=tool_name,
                    success=False,
                    error=error_text,
                ),
            )

    async def _execute_tool_calls(
        self,
        tool_calls: List[dict],
        allowed_tool_names: Set[str],
    ) -> List[
        Tuple[ToolMessage, ToolExecutionRecord]
    ]:
        """
        Yalnızca bütün çağrılar read-only ise paralel çalıştırır.

        En az bir write/side-effect tool varsa çağrıları sıralı çalıştırır.
        Bu, modelin kontrol ve yazma araçlarını yanlışlıkla aynı turda
        üretmesi halinde yan etki riskini azaltır.
        """

        if not tool_calls:
            return []

        all_read_only = all(
            self._is_read_only_tool(
                tool_call.get("name", "")
            )
            for tool_call in tool_calls
        )

        if all_read_only and len(tool_calls) > 1:
            return await asyncio.gather(
                *[
                    self._execute_tool_call(
                        tool_call=tool_call,
                        allowed_tool_names=(
                            allowed_tool_names
                        ),
                    )
                    for tool_call in tool_calls
                ]
            )

        results: List[
            Tuple[
                ToolMessage,
                ToolExecutionRecord,
            ]
        ] = []

        for tool_call in tool_calls:
            result = await self._execute_tool_call(
                tool_call=tool_call,
                allowed_tool_names=allowed_tool_names,
            )

            results.append(result)

        return results

    async def run(
        self,
        task_id: str,
        task_instruction: str,
        search_queries: List[str],
        retriever: DomainToolRetriever,
        dependency_context: str = "",
        requires_tool_execution: bool = True,
    ) -> AgentExecutionResult:
        """
        Görev için global Tool RAG çalıştırır, seçilen araçları modele bağlar
        ve ReAct döngüsünü yürütür.
        """

        print(
            f"\n [{self.title}] Görev alındı "
            f"({task_id}): {task_instruction}"
        )

        try:
            selected_tools = (
                await retriever.retrieve_for_agent(
                    domain=self.domain,
                    task_instruction=task_instruction,
                    search_queries=search_queries,
                    enforce_agent_domain=False,
                )
            )

        except Exception as exc:
            return AgentExecutionResult(
                task_id=task_id,
                agent_id=self.agent_id,
                agent_title=self.title,
                task_instruction=task_instruction,
                success=False,
                output="",
                error_code="TOOL_RETRIEVAL_ERROR",
                error=f"Tool retrieval hatası: {exc}",
            )

        if requires_tool_execution and not selected_tools:
            return AgentExecutionResult(
                task_id=task_id,
                agent_id=self.agent_id,
                agent_title=self.title,
                task_instruction=task_instruction,
                success=False,
                output="",
                error_code="TOOL_NOT_AVAILABLE",
                error=(
                    "Görevi gerçekleştirebilecek uygun "
                    "bir araç bulunamadı."
                ),
            )

        bound_tool_names = [
            tool.name
            for tool in selected_tools
        ]

        allowed_tool_names = set(
            bound_tool_names
        )

        selected_tool_domains = sorted(
            {
                TOOL_DOMAINS.get(
                    tool_name,
                    "unknown",
                )
                for tool_name in bound_tool_names
            }
        )

        foreign_tools = [
            tool_name
            for tool_name in bound_tool_names
            if TOOL_DOMAINS.get(tool_name)
            != self.domain
        ]

        if foreign_tools:
            print(
                f" [{self.title} | Global Routing] "
                f"Ajan domain'i={self.domain}; "
                f"farklı domain'den seçilen araçlar="
                f"{foreign_tools}"
            )

        if selected_tools:
            llm_with_tools = self.llm.bind_tools(
                selected_tools
            )
        else:
            llm_with_tools = self.llm

        now = datetime.now(
            ZoneInfo("Europe/Istanbul")
        )

        current_datetime = now.isoformat()
        today_string = now.date().isoformat()

        system_prompt = f"""
Sen '{self.title}' olarak çalışan özelleşmiş bir kurumsal işlem ajanısın.

GEÇERLİ ZAMAN:
- Saat dilimi: Europe/Istanbul
- Tarih: {today_string}
- Tarih ve saat: {current_datetime}

UZMANLIK VE SINIRLAR:
{self.expertise_rules}

SANA BAĞLANAN ARAÇLAR:
{", ".join(bound_tool_names) if bound_tool_names else "Araç bağlanmadı"}

ZORUNLU YÜRÜTME KURALLARI:

1. Kullanıcı gerçek sistem verisi istiyorsa veya gerçek bir sistem işlemi
   yapılmasını istiyorsa uygun aracı çağırmadan görevin tamamlandığını söyleme.

2. Yalnızca sana bağlanan araçları çağır.

3. Bağlanan araçların hiçbiri görevi gerçekten karşılamıyorsa benzer görünen
   yanlış bir aracı çağırma. Araç çağırmadan TOOL_NOT_AVAILABLE bildir.

4. Bir araç başarı sonucu döndürmedikçe işlem yapılmış, gönderilmiş,
   oluşturulmuş, rezerve edilmiş, güncellenmiş veya tamamlanmış sayılmaz.

5. Araç çıktısında bulunmayan bir sonucu, detay bilgisini, prosedürü,
   doğrulama adımını, teslim durumunu veya sistem davranışını uydurma.

6. Şarta bağlı işlemlerde önce koşulu doğrulayan aracı çağır. Sonucu gördükten
   sonra koşul sağlanıyorsa değişiklik yapan aracı çağır.

7. Kontrol aracı ile değişiklik aracını aynı turda çağırma. Önce kontrol
   sonucunu gör, ardından sonraki turda değişiklik aracını çağır.

8. Bağımsız salt-okuma araçlarını aynı turda çağırabilirsin.

9. Başka ajan çıktısına bağımlı görevlerde yalnızca aşağıdaki dependency
   context içinde açıkça bulunan doğrulanmış değerleri kullan. Eksik değeri
   tahmin etme.

10. "Bugün" ve "yarın" gibi göreli tarihleri Europe/Istanbul saat dilimine
    göre çöz ve araçlara ISO biçiminde gönder.

11. Görev tamamlandığında kısa, somut ve kanıta dayalı bir sonuç özeti yaz.

12. Tool çıktısını genişletme. Örneğin tool yalnızca bir MFA bağlantısının
    SMS ile gönderildiğini söylüyorsa QR tarama, altı haneli kod, kurtarma
    kodu veya erişim kısıtlaması gibi doğrulanmamış talimatlar ekleme.
""".strip()

        user_payload = (
            f"GÖREV:\n{task_instruction}"
        )

        if dependency_context:
            user_payload += (
                "\n\n"
                "ÖNCEKİ AJANLARDAN GELEN "
                "BAĞIMLILIK VERİSİ:\n"
                f"{dependency_context}"
            )

        messages = [
            SystemMessage(
                content=system_prompt
            ),
            HumanMessage(
                content=user_payload
            ),
        ]

        executed_tools: List[str] = []
        successful_tools: List[str] = []
        failed_tools: List[str] = []

        execution_records: List[
            ToolExecutionRecord
        ] = []

        try:
            for step in range(
                1,
                self.max_iterations + 1,
            ):
                ai_message = (
                    await llm_with_tools.ainvoke(
                        messages
                    )
                )

                messages.append(ai_message)

                if not ai_message.tool_calls:
                    final_summary = clean_thinking(
                        ai_message.content
                    )

                    if requires_tool_execution:
                        task_success = (
                            len(successful_tools) > 0
                            and len(failed_tools) == 0
                        )
                    else:
                        task_success = (
                            len(failed_tools) == 0
                            and bool(final_summary)
                        )

                    if task_success:
                        error_code = None
                        error_text = None
                    elif not executed_tools:
                        error_code = (
                            "NO_TOOL_EXECUTED"
                        )
                        error_text = (
                            "Görev, başarılı bir araç "
                            "çağrısı üretmeden sona erdi."
                        )
                    else:
                        error_code = (
                            "TOOL_EXECUTION_FAILED"
                        )
                        error_text = (
                            "Bir veya daha fazla araç "
                            "çağrısı başarısız oldu."
                        )

                    return AgentExecutionResult(
                        task_id=task_id,
                        agent_id=self.agent_id,
                        agent_title=self.title,
                        task_instruction=task_instruction,
                        success=task_success,
                        output=final_summary,
                        bound_tools=bound_tool_names,
                        executed_tools=executed_tools,
                        successful_tools=(
                            successful_tools
                        ),
                        failed_tools=failed_tools,
                        selected_tool_domains=(
                            selected_tool_domains
                        ),
                        execution_records=(
                            execution_records
                        ),
                        error_code=error_code,
                        error=error_text,
                    )

                print(
                    f" [{self.title} | Tur {step}] "
                    f"{len(ai_message.tool_calls)} "
                    f"araç çağrısı istendi..."
                )

                for tool_call in (
                    ai_message.tool_calls
                ):
                    executed_tools.append(
                        tool_call.get(
                            "name",
                            "",
                        )
                    )

                results = (
                    await self._execute_tool_calls(
                        tool_calls=(
                            ai_message.tool_calls
                        ),
                        allowed_tool_names=(
                            allowed_tool_names
                        ),
                    )
                )

                for (
                    tool_message,
                    execution_record,
                ) in results:
                    messages.append(tool_message)

                    execution_records.append(
                        execution_record
                    )

                    if execution_record.success:
                        successful_tools.append(
                            execution_record.tool_name
                        )
                    else:
                        failed_tools.append(
                            execution_record.tool_name
                        )

            return AgentExecutionResult(
                task_id=task_id,
                agent_id=self.agent_id,
                agent_title=self.title,
                task_instruction=task_instruction,
                success=False,
                output="",
                bound_tools=bound_tool_names,
                executed_tools=executed_tools,
                successful_tools=successful_tools,
                failed_tools=failed_tools,
                selected_tool_domains=selected_tool_domains,
                execution_records=execution_records,
                error_code="MAX_ITERATIONS_REACHED",
                error=(
                    "Ajan maksimum ReAct adım "
                    "sınırına ulaştı."
                ),
            )

        except Exception as exc:
            return AgentExecutionResult(
                task_id=task_id,
                agent_id=self.agent_id,
                agent_title=self.title,
                task_instruction=task_instruction,
                success=False,
                output="",
                bound_tools=bound_tool_names,
                executed_tools=executed_tools,
                successful_tools=successful_tools,
                failed_tools=failed_tools,
                selected_tool_domains=selected_tool_domains,
                execution_records=execution_records,
                error_code="AGENT_EXECUTION_ERROR",
                error=f"Ajan yürütme hatası: {exc}",
            )


def build_agent_registry() -> Dict[
    str,
    SpecializedAgent,
]:
    """
    Sistemdeki özelleşmiş ajanların merkezi kaydı.
    """

    agents = [
        SpecializedAgent(
            agent_id="hr_agent",
            domain="hr",
            title="İK Ajanı",
            expertise_rules=(
                "Çalışan özlük ve insan kaynakları işlemlerini yürütür. "
                "Aylık maaş bordrosu, net maaş sorgulama, yıllık izin "
                "bakiyesi, izin talebi oluşturma, iptal ve onaylama, "
                "ekip izin takvimi, hastalık izni, fazla mesai, vardiya, "
                "performans, prim, eğitim, sağlık sigortası ve çalışma "
                "belgesi işlemleri bu alana aittir. "
                "Önemli ayrım: 'Bu ayki maaşım', 'net maaşım' ve "
                "'bordrom' İK alanıdır. Maaş avansı, maaş ödeme IBAN'ı, "
                "vergi belgesi ve banka gelir yazısı Finans alanıdır."
            ),
        ),
        SpecializedAgent(
            agent_id="mail_agent",
            domain="mail",
            title="Mail Ajanı",
            expertise_rules=(
                "Yeni e-posta gönderme, taslak hazırlama, yanıtlama, "
                "yönlendirme, zamanlanmış gönderim, ofis dışı otomatik "
                "yanıt, e-posta arama, silme, arşivleme, geri çekme, "
                "okundu durumu, klasör ve filtre kuralı, ek listeleme, "
                "gönderen engelleme, takip bayrağı, dağıtım listesi ve "
                "e-posta takvim daveti işlemlerini yürütür. Başka bir "
                "görevin sonucunu e-postada kullanması gerekiyorsa "
                "yalnızca doğrulanmış dependency verisini kullanır."
            ),
        ),
        SpecializedAgent(
            agent_id="finance_agent",
            domain="finance",
            title="Finans Ajanı",
            expertise_rules=(
                "Masraf, harcırah, yemek kartı, maaş avansı, maaşın "
                "yatacağı IBAN değişikliği, vergi belgesi, bütçe, "
                "kurumsal kart, satın alma, tedarikçi, BES, banka için "
                "resmi maaş yazısı ve muhasebe döviz kuru işlemlerini "
                "yürütür. Önemli ayrım: Aylık maaş bordrosu ve net maaş "
                "sorgulaması Finans'a değil İK Ajanına aittir."
            ),
        ),
        SpecializedAgent(
            agent_id="it_agent",
            domain="it",
            title="IT Destek Ajanı",
            expertise_rules=(
                "VPN ve Active Directory erişimi, MFA sıfırlama, "
                "donanım arıza kaydı, yazılım lisansı, misafir Wi-Fi, "
                "mailbox kotası, ortak klasör, veritabanı ve Git repo "
                "erişimi, phishing bildirimi, MDM, yazıcı, IT aksesuarı, "
                "bulut VM, firewall, video konferans lisansı, zimmetli "
                "cihazlar ve IT destek kaydı işlemlerini yürütür."
            ),
        ),
        SpecializedAgent(
            agent_id="office_agent",
            domain="office",
            title="Ofis & İdari İşler Ajanı",
            expertise_rules=(
                "Toplantı odası, yemekhane menüsü, kırtasiye, iş "
                "seyahati, personel servisi, ziyaretçi kartı, otopark, "
                "kurye, hot-desk, şirket aracı, toplantı ikramı, giriş "
                "kartı, tesis bakım, klima, kayıp eşya, kişisel dolap, "
                "spor salonu, belge imhası ve şube iletişim işlemlerini "
                "yürütür."
            ),
        ),
    ]

    return {
        agent.agent_id: agent
        for agent in agents
    }
