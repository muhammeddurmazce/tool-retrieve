"""
Basit web arayüzü: sohbet + akış izi.

Çalıştırma:
    python app.py            # http://127.0.0.1:8765
    python app.py --port 9000

- Mesaj yazınca akışın izleri (planlama, araç araması, ajan adımları) canlı
  olarak sağ panelde görünür; asistanın son yanıtı sohbete düşer.
- Aynı sohbette devam edilirse önceki turlar ve kullanıcıdan bilgi bekleyen
  işlemler planlayıcıya bağlam olarak verilir.
- "Yeni sohbet" bağlamı sıfırlar. Sohbetler yalnızca bellekte tutulur; sayfa
  yenilenince yeni sohbet başlar. Tüm izler terminale de yazılır.

Ek kütüphane gerektirmez (http.server + asyncio).
"""

import argparse
import asyncio
import contextvars
import json
import logging
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from conversation import ConversationState

UI_FILE = Path(__file__).with_name("ui.html")
MAX_CONVERSATIONS = 50
JOB_TTL_SECONDS = 3600

logger = logging.getLogger("app")

# ---------------------------------------------------------------------------
# İz yakalama: logging kayıtlarını o anda çalışan işin olay listesine de yazar.
# contextvar asyncio görevlerine kopyalandığı için paralel ajanların logları da
# doğru işe düşer.
# ---------------------------------------------------------------------------

_current_job: contextvars.ContextVar[Optional["Job"]] = contextvars.ContextVar("current_job", default=None)

_NOISY_LOGGERS = ("httpx", "httpcore", "openai", "urllib3", "asyncio")


class TraceHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        job = _current_job.get()
        if job is None or record.name.startswith(_NOISY_LOGGERS):
            return
        try:
            text = record.getMessage().strip("\n")
        except Exception:
            return
        if text:
            job.add_event(text, record.levelname)


def setup_logging() -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(console)
    root.addHandler(TraceHandler())
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Durum
# ---------------------------------------------------------------------------

@dataclass
class Job:
    id: str
    conversation_id: str
    message: str
    started: float = field(default_factory=time.time)
    events: List[Dict[str, Any]] = field(default_factory=list)
    done: bool = False
    reply: Optional[str] = None
    details: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add_event(self, text: str, level: str = "INFO") -> None:
        with self.lock:
            self.events.append({"t": round(time.time() - self.started, 2), "level": level, "text": text})

    def snapshot(self, since: int) -> Dict[str, Any]:
        with self.lock:
            events = self.events[since:]
            return {
                "events": events,
                "next": since + len(events),
                "done": self.done,
                "reply": self.reply,
                "details": self.details if self.done else None,
                "error": self.error,
                "elapsed": round(time.time() - self.started, 1),
            }


@dataclass
class Conversation:
    id: str
    state: ConversationState = field(default_factory=ConversationState)
    busy: bool = False
    created: float = field(default_factory=time.time)


class AppState:
    def __init__(self) -> None:
        # Windows'ta varsayılan Proactor döngüsü, sunucu bağlantıyı kapattığında
        # zararsız ama gürültülü "ConnectionResetError [WinError 10054]" yazar;
        # Selector döngüsü bu sorunu yaşamaz (httpx ile sorunsuz çalışır).
        self.loop = (asyncio.SelectorEventLoop() if sys.platform == "win32"
                     else asyncio.new_event_loop())
        self.thread = threading.Thread(target=self._run_loop, daemon=True, name="assistant-loop")
        self.orchestrator = None
        self.conversations: Dict[str, Conversation] = {}
        self.jobs: Dict[str, Job] = {}
        self.lock = threading.Lock()

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def start(self) -> None:
        self.thread.start()
        # Orkestratör (LLM istemcileri, semafor) arka plan döngüsünde oluşturulur
        # ve hep o döngüde kullanılır.
        fut = asyncio.run_coroutine_threadsafe(self._build(), self.loop)
        self.orchestrator = fut.result()

    async def _build(self):
        from assistant import AssistantOrchestrator
        return AssistantOrchestrator()

    # ------------------------------------------------------------ sohbet

    def new_conversation(self) -> Conversation:
        with self.lock:
            conv = Conversation(id=uuid.uuid4().hex[:12])
            self.conversations[conv.id] = conv
            if len(self.conversations) > MAX_CONVERSATIONS:
                oldest = sorted(self.conversations.values(), key=lambda c: c.created)
                for c in oldest[: len(self.conversations) - MAX_CONVERSATIONS]:
                    if not c.busy:
                        self.conversations.pop(c.id, None)
        logger.info(f"\n===== [UI] Yeni sohbet: {conv.id} =====")
        return conv

    def drop_conversation(self, conv_id: str) -> None:
        with self.lock:
            conv = self.conversations.get(conv_id)
            if conv and not conv.busy:
                self.conversations.pop(conv_id, None)

    def submit(self, conv_id: str, message: str) -> Job:
        with self.lock:
            conv = self.conversations.get(conv_id)
            if conv is None:
                raise KeyError("Sohbet bulunamadı (sunucu yeniden başlamış olabilir). Yeni sohbet açın.")
            if conv.busy:
                raise RuntimeError("Bu sohbette önceki mesaj hâlâ işleniyor.")
            conv.busy = True
            now = time.time()
            for jid in [j.id for j in self.jobs.values() if j.done and now - j.started > JOB_TTL_SECONDS]:
                self.jobs.pop(jid, None)
            job = Job(id=uuid.uuid4().hex[:12], conversation_id=conv_id, message=message)
            self.jobs[job.id] = job
        asyncio.run_coroutine_threadsafe(self._run_job(conv, job), self.loop)
        return job

    async def _run_job(self, conv: Conversation, job: Job) -> None:
        token = _current_job.set(job)
        try:
            logger.info(f"\n===== [UI] Sohbet {conv.id} | Tur {len(conv.state.turns) + 1} =====\n"
                        f"[Kullanıcı] {job.message}")
            run = await self.orchestrator.handle_message_detailed(job.message, conv.state)
            logger.info(f"\n[Asistan | Yanıt]\n{run.response}")
            details = build_details(run, conv.state)
            with job.lock:
                job.reply, job.details = run.response, details
        except Exception as exc:  # arayüz düşmesin; hatayı göster
            logger.error(f"[UI] İşlem hatası: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            with job.lock:
                job.error = f"{type(exc).__name__}: {exc}"
                job.reply = "Bir hata oluştu; ayrıntılar akış izinde."
        finally:
            _current_job.reset(token)
            with job.lock:
                job.done = True
            conv.busy = False


def build_details(run, state: ConversationState) -> Dict[str, Any]:
    """Arayüzdeki 'Detaylar' bölümü için planı ve her alt isteğin sonucunu özetler."""
    from assistant import AssistantOrchestrator

    plan = []
    if run.plan:
        for t in run.plan.tasks:
            plan.append({
                "task_id": t.task_id, "agent_id": t.agent_id, "instruction": t.task_instruction,
                "search_queries": t.search_queries, "depends_on": t.depends_on, "condition": t.condition,
            })
    results = []
    for r in run.results:
        results.append({
            "task_id": r.task_id,
            "agent": r.agent_title,
            "instruction": r.task_instruction,
            "condition": r.condition,
            "status": AssistantOrchestrator.status_label(r),
            "success": r.success,
            "error_code": r.error_code,
            "error": r.error,
            "bound_tools": r.bound_tools,
            "calls": [
                {"tool": c.tool_name, "status": c.status, "args": c.args, "output": c.output, "error": c.error}
                for c in r.execution_records
            ],
            "questions": [m.get("question", "") for m in r.missing_info],
            "condition_not_met": r.condition_not_met,
            "abstentions": r.abstentions,
            "notes": r.notes,
        })
    return {
        "needs_agents": bool(run.plan and run.plan.needs_agents),
        "plan": plan,
        "results": results,
        "pending": [p.__dict__ for p in state.pending],
        "turns": len(state.turns),
    }


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

APP: Optional[AppState] = None


class Handler(BaseHTTPRequestHandler):
    server_version = "AssistantUI/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # erişim logları terminali kirletmesin
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        path, _, query = self.path.partition("?")
        if path in ("/", "/index.html"):
            self._send(200, UI_FILE.read_bytes(), "text/html; charset=utf-8")
            return
        if path.startswith("/api/jobs/"):
            job = APP.jobs.get(path.rsplit("/", 1)[-1])
            if not job:
                self._json(404, {"error": "İş bulunamadı."})
                return
            params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            since = int(params.get("since", "0") or 0)
            self._json(200, job.snapshot(since))
            return
        self._json(404, {"error": "Bulunamadı."})

    def do_POST(self) -> None:
        path = self.path.partition("?")[0]
        try:
            if path == "/api/conversations":
                body = self._body()
                if body.get("previous"):
                    APP.drop_conversation(str(body["previous"]))
                conv = APP.new_conversation()
                self._json(200, {"id": conv.id})
                return
            if path.startswith("/api/conversations/") and path.endswith("/messages"):
                conv_id = path.split("/")[3]
                text = str(self._body().get("text", "")).strip()
                if not text:
                    self._json(400, {"error": "Boş mesaj."})
                    return
                job = APP.submit(conv_id, text)
                self._json(200, {"job_id": job.id})
                return
        except KeyError as exc:
            self._json(404, {"error": str(exc.args[0] if exc.args else exc)})
            return
        except RuntimeError as exc:
            self._json(409, {"error": str(exc)})
            return
        except json.JSONDecodeError:
            self._json(400, {"error": "Geçersiz JSON."})
            return
        self._json(404, {"error": "Bulunamadı."})


def main(argv: Optional[List[str]] = None) -> int:
    global APP
    parser = argparse.ArgumentParser(description="Kurumsal asistan için basit web arayüzü")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    setup_logging()
    if not UI_FILE.exists():
        print(f"ui.html bulunamadı: {UI_FILE}")
        return 1
    print("Asistan hazırlanıyor (araç indeksi yükleniyor)...")
    APP = AppState()
    APP.start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"\nArayüz hazır: http://{args.host}:{args.port}  (durdurmak için Ctrl+C)\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nKapatılıyor...")
    finally:
        server.server_close()
        APP.loop.call_soon_threadsafe(APP.loop.stop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
