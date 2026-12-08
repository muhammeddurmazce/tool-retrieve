import asyncio
from datetime import date
from typing import Dict, List, Literal
from pydantic import BaseModel, Field
from config import get_router_llm
from retriever import DomainToolRetriever
from specialized_agent import (
    AgentExecutionResult,
    build_agent_registry,
    clean_thinking,
)

AgentId = Literal[
    "hr_agent",
    "mail_agent",
    "finance_agent",
    "it_agent",
    "office_agent",
]

AGENT_DIRECTORY_PROMPT = """
- hr_agent (İK Ajanı): Maaş/bordro, yıllık izin bakiyesi/talebi/iptali/onayı, ekip izin takvimi, hastalık raporu, evlilik/doğum/vefat izni, uzaktan çalışma, fazla mesai, vardiya, prim, performans, eğitim, çalışma belgesi, özel sağlık sigortası, çalışan referansı, İK politikaları.
- mail_agent (Mail Ajanı): Yeni e-posta gönderme, ileri tarihli mail planlama, taslak oluşturma, yanıtlama, iletme (forward), gelen kutusu arama, ofis dışı (OOO) otomatik yanıt, imza güncelleme, silme/arşivleme, klasör/kural yönetimi, spam engelleme, mail geri çekme, takvim daveti yanıtı.
- finance_agent (Finans Ajanı): Masraf/fiş girişi, maaş avansı, IBAN güncelleme, yıllık gelir vergisi belgesi, kurumsal kredi kartı limiti/ekstresi, yakıt/kilometre ve seyahat harcırahı, tedarikçi fatura onayı ve cari kaydı, satın alma (PO) durumu, departman bütçesi, yemek kartı, BES, kasa nakit, banka maaş yazısı.
- it_agent (IT Destek Ajanı): VPN ve Windows/AD şifre sıfırlama, laptop/klavye/yazıcı donanım arıza kaydı, yazılım lisansı ve kaldırma, misafir Wi-Fi, mail kotası, ortak klasör/veritabanı/Git erişimi, MFA sıfırlama, phishing bildirimi, MDM mobil kurulum, ek monitör/aksesuar, bulut VM, firewall kuralı, zimmet envanteri.
- office_agent (Ofis & İdari İşler Ajanı): Toplantı odası rezervasyonu/iptali, ziyaretçi giriş kartı, yemekhane menüsü, kırtasiye, iş seyahati (uçak/otel), personel servisi, otopark, kurye/kargo, ortak masa (hot-desk), şirket havuz aracı, toplantı ikramı, turnike kartı yenileme, tesis bakım/klima, kayıp eşya, dolap, spor salonu, evrak imha, şube adresleri.
""".strip()


class AgentTaskPlan(BaseModel):
    task_id: str = Field(description="Benzersiz görev kimliği (ör. 'task_1', 'task_2').")
    agent_id: AgentId = Field(description="Bu görevi yürütecek özelleşmiş ajanın kimliği.")
    task_instruction: str = Field(
        description=(
            "Özelleşmiş ajana verilecek tüm isim, tarih, tutar, konu ve şartları koruyan net görev talimatı."
        )
    )
    search_queries: List[str] = Field(
        description=(
            "Bu ajanın 20+ araçlık havuzundan ilgili araçları bulması için tarih/detaydan arındırılmış "
            "3-6 kelimelik kısa kurumsal arama başlıkları."
        )
    )
    depends_on: List[str] = Field(
        default_factory=list,
        description=(
            "Bu görev başka bir görevin üreteceği veriye bağlıysa o görevin task_id listesi "
            "(örn. ['task_1']). Bağımsızsa boş liste [] bırak."
        ),
    )


class AssistantPlan(BaseModel):
    needs_agents: bool = Field(
        description="Mesaj herhangi bir kurumsal işlem/araç gerektiriyorsa True, yalnızca selamlaşma veya genel sohbetse False."
    )
    tasks: List[AgentTaskPlan] = Field(
        default_factory=list,
        description="Çalıştırılacak özelleşmiş ajan görevlerinin listesi.",
    )


class AssistantOrchestrator:
    """
    Kullanıcıyı karşılayan ön yüz Asistanı:
    1. Mesajı analiz eder, alt görevlere ayırır ve özelleşmiş ajanlara atar.
    2. Bağımsız görevleri paralel, bağımlı görevleri sıralı dalgalar halinde yürütür.
    3. Ajanların sonuçlarını (başarılı/başarısız) değerlendirip nihai yanıtı üretir.
    """

    def __init__(self):
        self.retriever = DomainToolRetriever()
        self.agents = build_agent_registry()
        router_base = get_router_llm()
        self.planner_llm = router_base.with_structured_output(AssistantPlan)
        self.synthesizer_llm = router_base

    async def _plan_tasks(self, user_query: str) -> AssistantPlan:
        today_str = date.today().isoformat()
        prompt = f"""Sen kurumsal bir ön yüz Asistanısın. Bugünün tarihi: {today_str}.
Kullanıcının mesajını analiz et; bir veya daha fazla işlem barındırıyorsa bunları uygun özelleşmiş ajanlara görev olarak ayır.

Mevcut Özelleşmiş Ajanlar:
{AGENT_DIRECTORY_PROMPT}

Planlama Kuralları:
1. AYNI AJAN GRUPLAMASI: Aynı ajanın uzmanlık alanına giren ve birbirine şartla bağlı işleri (ör. İK'da izin bakiyesi kontrol et + yeterliyse izin gir) tek bir ajan görevi altında topla; `search_queries` listesine her alt eylem için ayrı kısa başlık koy.
2. FARKLI AJANLAR: Farklı ajanlara giden bağımsız işleri ayrı `AgentTaskPlan` olarak yaz ve `depends_on=[]` bırak (paralel çalışsınlar).
3. ÇAPRAZ BAĞIMLILIK: Bir ajanın işi başka bir ajanın getireceği sonuca bağlıysa (ör. İK'dan maaş bilgisini getirip o tutarı Mail Ajanı ile gönder), ikinci görevin `depends_on` alanına ilk görevin `task_id`'sini ekle.
4. KURUMSAL TERCÜME (`search_queries`): Argo, mecaz veya günlük konuşmayı kısa (3-6 kelimelik) kurumsal eylem başlıklarına çevir.
5. OLUMSUZLARI ELE: Kullanıcının "yapma", "gerek yok", "kendim hallettim" dediği işleri plana ekleme.
6. SOHBET KONTROLÜ: Mesaj sadece "Merhaba", "Neler yapabilirsin?" gibi araç gerektirmeyen bir ifadeyse `needs_agents=False` ve `tasks=[]` döndür.

Kullanıcı Mesajı:
"{user_query}"
"""
        return await self.planner_llm.ainvoke(prompt)

    async def _execute_plan(self, plan: AssistantPlan) -> List[AgentExecutionResult]:
        """Görevleri bağımlılıklarına (depends_on) göre paralel dalgalar halinde çalıştırır."""
        pending: Dict[str, AgentTaskPlan] = {t.task_id: t for t in plan.tasks}
        valid_ids = set(pending.keys())
        completed: Dict[str, AgentExecutionResult] = {}
        ordered_results: List[AgentExecutionResult] = []
        wave_no = 0

        while pending:
            wave_no += 1
            ready_tasks: List[AgentTaskPlan] = []
            for task in pending.values():
                real_deps = [d for d in task.depends_on if d in valid_ids]
                if all(d in completed for d in real_deps):
                    ready_tasks.append(task)

            if not ready_tasks:
                ready_tasks = list(pending.values())

            mode = "PARALEL" if len(ready_tasks) > 1 else "TEKİL"
            print(
                f"\n[Asistan | Dalga {wave_no} - {mode}] "
                f"Çalıştırılacak Ajanlar: {[t.agent_id for t in ready_tasks]}"
            )

            async def _run_single(task: AgentTaskPlan) -> AgentExecutionResult:
                agent = self.agents.get(task.agent_id)
                if not agent:
                    return AgentExecutionResult(
                        task_id=task.task_id,
                        agent_id=task.agent_id,
                        agent_title=task.agent_id,
                        task_instruction=task.task_instruction,
                        success=False,
                        output="",
                        error=f"Tanımsız ajan: {task.agent_id}",
                    )

                dep_lines = []
                for dep_id in task.depends_on:
                    dep_res = completed.get(dep_id)
                    if dep_res:
                        status_txt = "BAŞARILI" if dep_res.success else "BAŞARISIZ"
                        content = dep_res.output or dep_res.error or "Çıktı yok"
                        dep_lines.append(
                            f"- [{dep_res.agent_title} | {status_txt}]: {content}"
                        )
                dep_context = "\n".join(dep_lines)

                return await agent.run(
                    task_id=task.task_id,
                    task_instruction=task.task_instruction,
                    search_queries=task.search_queries,
                    retriever=self.retriever,
                    dependency_context=dep_context,
                )

            wave_results = await asyncio.gather(*[_run_single(t) for t in ready_tasks])

            for task, res in zip(ready_tasks, wave_results):
                completed[task.task_id] = res
                ordered_results.append(res)
                pending.pop(task.task_id, None)

        return ordered_results

    async def _synthesize_final_response(
        self,
        user_query: str,
        results: List[AgentExecutionResult],
    ) -> str:
        """Ajanlardan dönen tüm sonuçları tek ve anlaşılır bir final yanıtta birleştirir."""
        report_blocks = []
        for idx, res in enumerate(results, 1):
            status = "BAŞARILI" if res.success else "BAŞARISIZ"
            detail = (
                res.output
                if res.success
                else (res.error or res.output or "Bilinmeyen hata")
            )
            report_blocks.append(
                f"{idx}. Ajan: {res.agent_title} ({res.agent_id})\n"
                f"   Görev: {res.task_instruction}\n"
                f"   Durum: {status}\n"
                f"   Rapor: {detail}"
            )

        reports_text = "\n\n".join(report_blocks)
        prompt = f"""Sen kullanıcıyla doğrudan iletişim kuran kurumsal Asistansın.
Aşağıdaki kullanıcı isteği ilgili özelleşmiş ajanlara iletildi ve ajanlardan gelen raporlar hazırlandı.

Kurallar:
- Kullanıcıya doğal, net ve düzenli bir Türkçe yanıt ver.
- Başarılı olan işlemleri somut verilerle (tutar, tarih, alıcı, kayıt no vb.) özetle.
- Başarısız olan veya eksik bilgi nedeniyle yapılamayan bir işlem varsa bunu açıkça bildir ve kullanıcıdan ne gerektiğini söyle.
- İç sistem terimlerinden ("task_1", "domain", "RAG" vb.) bahsetme.

Kullanıcı Mesajı:
"{user_query}"

Özelleşmiş Ajan Raporları:
{reports_text}
"""
        ai_msg = await self.synthesizer_llm.ainvoke(prompt)
        return clean_thinking(ai_msg.content)

    async def handle_message(self, user_query: str) -> str:
        plan = await self._plan_tasks(user_query)

        if not plan.needs_agents or not plan.tasks:
            print("[Asistan] Özelleşmiş ajan gerekmiyor, doğrudan yanıt üretiliyor.")
            prompt = (
                f"Sen kurumsal bir asistansın. Şu alanlarda yardımcı olabilirsin:\n"
                f"{AGENT_DIRECTORY_PROMPT}\n\n"
                f"Kullanıcı mesajına kısa ve kibar bir Türkçe yanıt ver:\n\"{user_query}\""
            )
            ai_msg = await self.synthesizer_llm.ainvoke(prompt)
            return clean_thinking(ai_msg.content)

        print(f"[Asistan] {len(plan.tasks)} ajan görevi planlandı:")
        for t in plan.tasks:
            deps = f" | bağımlılık={t.depends_on}" if t.depends_on else ""
            print(
                f"  - {t.task_id} -> {t.agent_id} | search_queries={t.search_queries}{deps}"
            )

        results = await self._execute_plan(plan)
        return await self._synthesize_final_response(user_query, results)
