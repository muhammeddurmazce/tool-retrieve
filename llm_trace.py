"""
LLM çağrılarının izi: her adımın tam ve ham çıktısı.

Projedeki bütün LLM çağrıları call() üzerinden yapılır. Davranış değişmez; yalnızca kaydedilir.

- Eval'lerde capture() bir öğenin (sorgu, senaryo, konuşma turu) bütün çağrılarını toplar.
  report() onları çalıştırma klasörüne (llm_calls.jsonl) yazar; öğe hatalıysa her adımın tam
  çıktısını terminale de basar (--llm-output hata|hepsi|kapali). Hatalı öğelerde prompt da
  dosyaya yazılır.
- main.py ve app.py için LLM_TRACE=1: her çıktı geldiği anda terminale basılır.
- Arayüzün akış izi (flow_trace) açıksa giden mesajlar ve araç tanımları da oraya yazılır.

Çıktı kesilmez ve temizlenmez: <think> bölümü ve bozuk JSON olduğu gibi görünür.
"""

import asyncio
import json
import os
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence

from langchain_core.utils.function_calling import convert_to_openai_tool

import flow_trace
import run_log

OUTPUT_MODES = ("hata", "hepsi", "kapali")
CALLS_FILE = "llm_calls.jsonl"


@dataclass
class LLMCall:
    step: str                       # ör. "planlayıcı", "mail_agent / task_1 / tur 2"
    seconds: float = 0.0
    output: str = ""                # ham metin (kesilmemiş)
    reasoning: str = ""             # sunucu ayrı alanda döndürüyorsa düşünme metni
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    invalid_tool_calls: List[Dict[str, Any]] = field(default_factory=list)   # ayrıştırılamayan çağrılar
    finish_reason: str = ""         # "length": çıktı token sınırında kesilmiş
    error: str = ""                 # yanıt alınamadıysa neden
    problem: str = ""               # yanıt alındı ama kod kullanamadı (ör. geçersiz JSON)
    prompt: Any = None


_calls: ContextVar[Optional[List[LLMCall]]] = ContextVar("llm_calls", default=None)
_mode = "hata"


# ---------------------------------------------------------------- kayıt

def _text(content: Any) -> str:
    if content is None:
        return ""
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)


def _prompt(payload: Any) -> Any:
    """Prompt'un o anki kopyası (mesaj listesi sonraki turda uzar)."""
    if isinstance(payload, str):
        return payload
    out = []
    for m in payload:
        item = {"role": getattr(m, "type", type(m).__name__), "content": _text(getattr(m, "content", m))}
        if getattr(m, "tool_calls", None):
            item["tool_calls"] = [{"name": c.get("name"), "args": c.get("args")} for c in m.tool_calls]
        out.append(item)
    return out


def _fill(rec: LLMCall, out: Any) -> None:
    if hasattr(out, "model_dump_json") and not hasattr(out, "content"):     # with_structured_output
        rec.output = out.model_dump_json()
        return
    rec.output = _text(getattr(out, "content", out))
    rec.reasoning = _text((getattr(out, "additional_kwargs", None) or {}).get("reasoning_content"))
    rec.tool_calls = [{"name": c.get("name"), "args": c.get("args")} for c in getattr(out, "tool_calls", None) or []]
    rec.invalid_tool_calls = [{"name": c.get("name"), "args": c.get("args"), "error": c.get("error")}
                              for c in getattr(out, "invalid_tool_calls", None) or []]
    rec.finish_reason = str((getattr(out, "response_metadata", None) or {}).get("finish_reason") or "")


async def call(step: str, llm: Any, payload: Any, timeout: float, tools: Sequence[Any] = ()) -> Any:
    """asyncio.wait_for(llm.ainvoke(payload), timeout) ile aynı; ek olarak kaydeder. tools: llm'e bağlı araçlar, yalnızca iz için."""
    if flow_trace.active():
        with flow_trace.span("model", step, messages=_prompt(payload), tools=[convert_to_openai_tool(t)["function"] for t in tools]) as got:
            out = await _recorded(step, llm, payload, timeout)
            rec, usage = LLMCall(step), getattr(out, "usage_metadata", None) or {}
            _fill(rec, out)
            got.update(text=rec.output, reasoning=rec.reasoning, tool_calls=rec.tool_calls, invalid_tool_calls=rec.invalid_tool_calls,
                       finish_reason=rec.finish_reason, tokens_in=usage.get("input_tokens"), tokens_out=usage.get("output_tokens"),
                       model=(getattr(out, "response_metadata", None) or {}).get("model_name"))
            return out
    return await _recorded(step, llm, payload, timeout)


async def _recorded(step: str, llm: Any, payload: Any, timeout: float) -> Any:
    sink, live = _calls.get(), os.getenv("LLM_TRACE") == "1"
    if sink is None and not live:
        return await asyncio.wait_for(llm.ainvoke(payload), timeout=timeout)
    rec = LLMCall(step=step, prompt=_prompt(payload) if sink is not None else None)
    t0 = time.perf_counter()
    try:
        out = await asyncio.wait_for(llm.ainvoke(payload), timeout=timeout)
        _fill(rec, out)
        return out
    except BaseException as exc:            # iptal (dış zaman aşımı) dahil
        rec.error = f"{type(exc).__name__}: {exc}".rstrip(": ")
        raise
    finally:
        rec.seconds = round(time.perf_counter() - t0, 2)
        if sink is not None:
            sink.append(rec)
        if live:
            run_log.safe_write(sys.stdout, format_call(rec) + "\n")
            sys.stdout.flush()


def mark_problem(step: str, reason: str) -> None:
    """Son çağrının yanıtı geldi ama kullanılamadı (ör. JSON ayrıştırılamadı)."""
    for rec in reversed(_calls.get() or []):
        if rec.step == step:
            if not rec.error:
                rec.problem = reason
            return


@contextmanager
def capture() -> Iterator[List[LLMCall]]:
    """Blok içindeki (paralel çalışanlar dahil) bütün LLM çağrılarını toplar."""
    calls: List[LLMCall] = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


# ---------------------------------------------------------------- gösterim

def _indent(text: str) -> str:
    return "\n".join("        │ " + line for line in text.splitlines())


def format_call(rec: LLMCall, position: str = "") -> str:
    head = f"      ── LLM {position}{rec.step} | {rec.seconds:.1f} sn"
    if rec.finish_reason:
        head += f" | bitiş={rec.finish_reason}" + (" (ÇIKTI KESİLMİŞ)" if rec.finish_reason == "length" else "")
    lines = [head]
    if rec.error:
        lines.append(f"        !! yanıt alınamadı: {rec.error}")
    if rec.problem:
        lines.append(f"        !! yanıt kullanılamadı: {rec.problem}")
    if rec.reasoning:
        lines += ["        düşünme:", _indent(rec.reasoning)]
    if rec.output.strip():
        lines += ["        çıktı:", _indent(rec.output)]
    elif not rec.error and not rec.tool_calls and not rec.invalid_tool_calls:
        lines.append("        çıktı: (boş)")
    for c in rec.tool_calls:
        lines.append(f"        araç çağrısı: {c['name']} {json.dumps(c['args'], ensure_ascii=False, default=str)}")
    for c in rec.invalid_tool_calls:
        lines.append(f"        !! geçersiz araç çağrısı: {c['name']} {c['args']!r} ({c['error']})")
    return "\n".join(lines)


# ---------------------------------------------------------------- eval yardımcıları

def add_argument(parser: Any) -> None:
    parser.add_argument("--llm-output", choices=OUTPUT_MODES, default=None,
                        help="LLM çıktılarının tamamını terminale bas: hata (varsayılan) yalnızca hatalı öğelerde, "
                             "hepsi her öğede, kapali hiçbirinde. Hepsi her durumda llm_calls.jsonl'a yazılır. "
                             "Heldout içeren setlerde varsayılan kapali")


def setup(mode: Optional[str], heldout: bool = False) -> None:
    global _mode
    _mode = mode or ("kapali" if heldout else "hata")


def report(label: str, calls: List[LLMCall], failed: bool, shown: Optional[List[LLMCall]] = None) -> None:
    """
    Öğenin çağrılarını dosyaya yazar; hatalıysa (veya mod "hepsi" ise) terminale basar.
    shown: hatada yalnızca bu çağrılar basılır (verilmezse hepsi).
    """
    for n, rec in enumerate(calls, 1):
        row = {"item": label, "failed": failed, "call": n, **asdict(rec)}
        if not failed:
            row.pop("prompt")
        run_log.append_jsonl(CALLS_FILE, row)
    if _mode == "hepsi" or (failed and _mode == "hata"):
        selected = calls if shown is None or _mode == "hepsi" else shown
        for n, rec in enumerate(selected, 1):
            print(format_call(rec, f"{n}/{len(selected)} | "), flush=True)
