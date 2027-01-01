"""
Web arayüzü: sohbet + akış izi.

    python app.py                # http://127.0.0.1:8765
    python app.py --port 9000

Sol tarafta sohbet, sağda seçili mesajın canlı izi ve ajanlara verilen işler görünür. "Yeni sohbet" geçmişi sıfırlar.
Sohbetler yalnızca bellekte tutulur. Ek kütüphane gerektirmez (http.server + asyncio).
"""
import argparse
import asyncio
import contextvars
import json
import logging
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from agent import Conversation, Reply
from team import TeamAssistant

UI_FILE = Path(__file__).with_name("ui.html")
MAX_CHATS = 50
RUN_TTL_SECONDS = 3600
NOISY_LOGGERS = ("httpx", "httpcore", "openai", "urllib3", "asyncio")

logger = logging.getLogger("app")


# ---------------------------------------------------------------- durum

@dataclass
class Run:
    """Bir mesajın işlenmesi; tarayıcı bitene kadar snapshot ile izler."""
    message: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started: float = field(default_factory=time.time)
    events: List[Dict[str, Any]] = field(default_factory=list)
    done: bool = False
    reply: Optional[str] = None
    details: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def add_event(self, text: str, level: str) -> None:
        self.events.append({"t": round(time.time() - self.started, 2), "level": level, "text": text})

    def snapshot(self, since: int) -> Dict[str, Any]:
        done = self.done            # önce okunur: bittiyse olayların hepsi listededir
        events = self.events[since:]
        return {"events": events, "next": since + len(events), "done": done, "reply": self.reply, "details": self.details,
                "error": self.error, "elapsed": round(time.time() - self.started, 1)}


@dataclass
class Chat:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    conversation: Conversation = field(default_factory=Conversation)
    busy: bool = False


# Günlük kayıtları o anda işlenen mesajın izine de yazılır. Değişken asyncio görevlerine kopyalandığı için aynı anda
# çalışan ajanların kayıtları da doğru mesaja düşer.
current_run: contextvars.ContextVar[Optional[Run]] = contextvars.ContextVar("current_run", default=None)


class TraceHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        run = current_run.get()
        if run is not None and not record.name.startswith(NOISY_LOGGERS):
            run.add_event(record.getMessage().strip(), record.levelname)


def reply_details(reply: Reply) -> Dict[str, Any]:
    """Arayüzdeki 'Ajanlara verilen işler' bölümü."""
    return {"error": reply.error, "questions": len(reply.questions), "jobs": [
        {"agent": j.agent, "work": j.work, "queries": j.reply.queries, "bound_tools": j.reply.bound_tools,
         "calls": [{"tool": c.tool_name, "status": c.status, "args": c.args, "output": c.output} for c in j.reply.calls],
         "questions": [q.get("question", "") for q in j.reply.questions], "note": j.reply.text, "error": j.reply.error}
        for j in reply.jobs]}


class App:
    """Asistanı kendi asyncio döngüsünde çalıştırır; HTTP iş parçacıkları buradan mesaj verir ve izler."""

    def __init__(self, build: Callable[[], Any] = TeamAssistant) -> None:
        # Windows'un varsayılan Proactor döngüsü, sunucu bağlantıyı kapatınca zararsız ama gürültülü
        # "ConnectionResetError [WinError 10054]" yazar; Selector döngüsü yazmaz.
        self.loop = asyncio.SelectorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
        self.chats: Dict[str, Chat] = {}
        self.runs: Dict[str, Run] = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._run_loop, daemon=True, name="assistant-loop").start()

        async def create() -> Any:      # model istemcileri kullanılacakları döngüde oluşturulur
            return build()
        self.assistant = asyncio.run_coroutine_threadsafe(create(), self.loop).result()

    def _run_loop(self) -> None:
        self.loop.run_forever()
        self.loop.close()

    def new_chat(self, previous: str = "") -> Chat:
        with self.lock:
            idle = [c.id for c in self.chats.values() if not c.busy]
            for chat_id in {previous} & set(idle) | set(idle[:max(0, len(self.chats) + 1 - MAX_CHATS)]):
                del self.chats[chat_id]
            chat = Chat()
            self.chats[chat.id] = chat
        return chat

    def submit(self, chat_id: str, message: str) -> Run:
        with self.lock:
            chat = self.chats.get(chat_id)
            if chat is None:
                raise KeyError("Sohbet bulunamadı (sunucu yeniden başlamış olabilir). Yeni sohbet açın.")
            if chat.busy:
                raise RuntimeError("Bu sohbette önceki mesaj hâlâ işleniyor.")
            chat.busy = True
            for old in [r.id for r in self.runs.values() if r.done and time.time() - r.started > RUN_TTL_SECONDS]:
                del self.runs[old]
            run = Run(message)
            self.runs[run.id] = run
        asyncio.run_coroutine_threadsafe(self._process(chat, run), self.loop)
        return run

    async def _process(self, chat: Chat, run: Run) -> None:
        current_run.set(run)
        try:
            logger.info(f"[Kullanıcı] {run.message}")
            reply = await self.assistant.handle(run.message, chat.conversation)
            logger.info(f"[Yanıt] {reply.text}")
            run.reply, run.details = reply.text, reply_details(reply)
        except Exception as exc:        # arayüz beklemede kalmasın
            logger.exception("Mesaj işlenemedi")
            run.reply, run.error = "Bir hata oluştu; ayrıntılar akış izinde.", f"{type(exc).__name__}: {exc}"
        finally:
            chat.busy = False
            run.done = True


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    app: App        # make_server verir

    def log_message(self, *_: Any) -> None:     # erişim kayıtları terminali doldurmasın
        pass

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path, _, query = self.path.partition("?")
        if path in ("/", "/index.html"):
            return self._send(200, UI_FILE.read_bytes(), "text/html; charset=utf-8")
        run = self.app.runs.get(path.removeprefix("/api/runs/"))
        if run is None:
            return self._json(404, {"error": "Bulunamadı."})
        since = query.removeprefix("since=")
        self._json(200, run.snapshot(int(since) if since.isdigit() else 0))

    def do_POST(self) -> None:
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            parts = self.path.strip("/").split("/")
            if parts == ["api", "chats"]:
                return self._json(200, {"id": self.app.new_chat(str(body.get("previous") or "")).id})
            if len(parts) == 4 and parts[:2] == ["api", "chats"] and parts[3] == "messages":
                text = str(body.get("text", "")).strip()
                if not text:
                    return self._json(400, {"error": "Boş mesaj."})
                return self._json(200, {"run_id": self.app.submit(parts[2], text).id})
            self._json(404, {"error": "Bulunamadı."})
        except KeyError as exc:
            self._json(404, {"error": exc.args[0]})
        except RuntimeError as exc:
            self._json(409, {"error": str(exc)})
        except (ValueError, AttributeError):
            self._json(400, {"error": "Geçersiz istek."})


def make_server(app: App, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), type("AppHandler", (Handler,), {"app": app}))
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Kurumsal asistan için web arayüzü")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[logging.StreamHandler(sys.stdout), TraceHandler()])
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    print("Asistan hazırlanıyor (araç indeksi yükleniyor)...")
    server = make_server(App(), args.host, args.port)
    print(f"\nArayüz hazır: http://{args.host}:{args.port}  (durdurmak için Ctrl+C)\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nKapatılıyor...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
