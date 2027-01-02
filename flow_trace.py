"""
Akış izi: her katmana giden ve ondan gelen veri, olduğu gibi ve çalışırken.

Katman adımını span() ile sarar. Açılışta giden veri, kapanışta gelen veri ve süre dinleyiciye verilir. İçeride açılan
adımlar (ajanın araması, model ve araç çağrıları) dıştakine bağlanır; aynı anda çalışan ajanlar karışmaz.
Dinleyici yoksa (eval, konsol) hiçbir şey kaydedilmez. Arayüz (app.py) her mesaj için bir dinleyici kurar.

kind: model (asistan ve ajanların LLM çağrıları) | agent (ajana verilen iş) | hold (başka ajanı beklediği için
verilmeyen iş) | search (araç araması) | tool (araç çağrısı; find_tools ve ask_user dahil)
"""
import itertools
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, Optional

_listener: ContextVar[Optional[Callable[[Dict[str, Any]], None]]] = ContextVar("flow_listener", default=None)
_parent: ContextVar[Optional[int]] = ContextVar("flow_parent", default=None)
_ids = itertools.count(1)


def listen(listener: Callable[[Dict[str, Any]], None]) -> None:
    """Bu asyncio görevinde ve açacağı görevlerde izi dinleyiciye verir."""
    _listener.set(listener)


def active() -> bool:
    return _listener.get() is not None


@contextmanager
def span(kind: str, title: str, /, **sent: Any) -> Iterator[Dict[str, Any]]:
    """Bir adım. Gelen veri, verilen sözlüğe yazılır; hata da kaydedilir ve yoluna devam eder."""
    listener, received = _listener.get(), {}
    if listener is None:
        yield received
        return
    step, t0 = next(_ids), time.perf_counter()
    listener({"id": step, "parent": _parent.get(), "kind": kind, "title": title, "sent": sent})
    token = _parent.set(step)
    try:
        yield received
    except BaseException as exc:            # iptal (zaman aşımı) dahil
        received["error"] = f"{type(exc).__name__}: {exc}".rstrip(": ")
        raise
    finally:
        _parent.reset(token)
        listener({"id": step, "received": received, "seconds": round(time.perf_counter() - t0, 2)})
