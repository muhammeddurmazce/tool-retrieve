"""
Eval çalıştırmalarının kaydı (dokümantasyon için).

Her eval betiği run_saved() ile başlatılır; ekrana yazılan her şey aynı anda dosyaya da yazılır.
Her çalıştırma kendi klasörüne düşer:

    eval_runs/
      INDEX.md                                   tüm çalıştırmaların tek satırlık listesi
      2030-01-07_143005_eval_multiturn_yeni/
        output.txt                               ekran çıktısının tamamı
        llm_calls.jsonl                          her LLM çağrısının tam çıktısı (bkz. llm_trace.py)
        meta.json                                komut, commit, profil, süre, çıkış kodu, özet sayılar

Kayıtlarda adresler maskelenir: iç sunucu adresleri hata mesajlarında geçebilir.
EVAL_RUNS_DIR ortam değişkeni klasörü değiştirir; "off" kaydı kapatır.
"""

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = "eval_runs"

_URL_RX = re.compile(r"\b(?:https?|wss?)://[^\s'\"<>)\]]+")
_INDEX_HEADER = (
    "# Eval çalıştırmaları\n\n"
    "| Zaman | Eval | Profil | Commit | Özet | Süre | Durum | Klasör |\n"
    "|---|---|---|---|---|---|---|---|\n"
)

# Betiklerin note() ile eklediği yapılandırılmış bilgiler (profil, seçenekler, özet sayılar).
_notes: Dict[str, Any] = {}
_folder: Optional[Path] = None      # etkin çalıştırmanın klasörü


def note(**values: Any) -> None:
    """meta.json'a alan ekler. 'summary' INDEX.md satırında da görünür."""
    _notes.update(values)


def append_jsonl(name: str, row: Dict[str, Any]) -> None:
    """Etkin çalıştırmanın klasöründeki dosyaya bir satır ekler; kayıt kapalıysa bir şey yapmaz."""
    if _folder is not None:
        with (_folder / name).open("a", encoding="utf-8") as f:
            f.write(mask(json.dumps(row, ensure_ascii=False, default=str)) + "\n")


def mask(text: str) -> str:
    return _URL_RX.sub("<adres>", text)


def safe_write(stream: Any, text: str) -> None:
    """Akışın kodlamasında olmayan karakter (Windows'ta yönlendirilmiş çıktı + emoji) ölçümü düşürmesin."""
    try:
        stream.write(text)
    except UnicodeEncodeError:
        enc = getattr(stream, "encoding", None) or "ascii"
        stream.write(text.encode(enc, errors="replace").decode(enc))


class _Tee:
    """Yazılanı hem asıl akışa hem kayıt dosyasına (maskelenmiş, satır satır) yazar."""

    def __init__(self, stream: Any, file: Any):
        self._stream, self._file, self._buffer = stream, file, ""

    def write(self, text: str) -> int:
        safe_write(self._stream, text)
        self._buffer += text
        # Satır tamamlanınca yazılır ki ikiye bölünmüş bir adres maskesiz kalmasın.
        if "\n" in self._buffer:
            done, self._buffer = self._buffer.rsplit("\n", 1)
            self._file.write(mask(done) + "\n")
            self._file.flush()
        return len(text)

    def flush(self) -> None:
        self._stream.flush()

    def finish(self) -> None:
        if self._buffer:
            self._file.write(mask(self._buffer) + "\n")
            self._buffer = ""

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                             encoding="utf-8", timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _script_path(script: str) -> str:
    """Betiğin depo köküne göre yolu (ör. evals/eval_planner.py)."""
    try:
        return Path(script).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(script).name


def _swap_log_streams(old: Any, new: Any) -> None:
    """Log satırları da kaydedilsin: handler'lar akışı import sırasında tutmuş olur."""
    for h in logging.getLogger().handlers:
        if isinstance(h, logging.StreamHandler) and h.stream is old:
            h.setStream(new)


def _summary_text(summary: Any) -> str:
    if isinstance(summary, dict):
        return ", ".join(f"{k}: {v}" for k, v in summary.items())
    return str(summary or "-")


def _append_index(base: Path, name: str, meta: Dict[str, Any]) -> None:
    index = base / "INDEX.md"
    commit = (meta["commit"] or "-") + ("+" if meta["uncommitted_changes"] else "")
    cells = [meta["started"], meta["eval"], str(meta.get("profile", "-")), commit,
             _summary_text(meta.get("summary")), f"{meta['seconds']:.0f} sn", meta["status"], f"[{name}]({name}/)"]
    row = "| " + " | ".join(c.replace("|", "/").replace("\n", " ") for c in cells) + " |\n"
    new = not index.exists()
    with index.open("a", encoding="utf-8") as f:
        f.write((_INDEX_HEADER if new else "") + mask(row))


def run_saved(script: str, main: Callable[[], Awaitable[int]]) -> int:
    """main()'i çalıştırır ve çıktısını kaydeder. Döner: çıkış kodu."""
    global _folder
    target = os.getenv("EVAL_RUNS_DIR", DEFAULT_DIR)
    if target.strip().lower() == "off":
        return asyncio.run(main())

    _notes.clear()
    eval_name = Path(script).stem
    started = datetime.now()
    base = ROOT / target            # mutlak yol verilirse ROOT yok sayılır
    base.mkdir(parents=True, exist_ok=True)
    stem = f"{started:%Y-%m-%d_%H%M%S}_{eval_name}"
    folder, n = base / stem, 1
    while folder.exists():
        n += 1
        folder = base / f"{stem}_{n}"
    folder.mkdir()
    _folder = folder

    meta: Dict[str, Any] = {
        "eval": eval_name,
        "command": mask("python " + " ".join([_script_path(script), *sys.argv[1:]])),
        "started": started.strftime("%Y-%m-%d %H:%M:%S"),
        "commit": _git("rev-parse", "--short", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        # Commit'lenmemiş değişiklik varsa sonuç o commit'in sonucu değildir.
        "uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }
    status, code, bad_args = "yarıda kaldı", 1, False
    t0 = time.perf_counter()
    out, err = sys.stdout, sys.stderr
    file = (folder / "output.txt").open("w", encoding="utf-8")
    tee_out, tee_err = _Tee(out, file), _Tee(err, file)
    sys.stdout, sys.stderr = tee_out, tee_err
    _swap_log_streams(out, tee_out)
    _swap_log_streams(err, tee_err)
    try:
        code = asyncio.run(main())
        status = "tamamlandı"
        bad_args = code == 2        # betik seçenekleri reddetti; ölçüm yapılmadı
        return code
    except SystemExit:              # argparse: --help veya geçersiz seçenek; ölçüm yapılmadı
        bad_args = True
        raise
    except Exception as exc:
        status = f"hata: {type(exc).__name__}"
        raise
    finally:
        _swap_log_streams(tee_out, out)
        _swap_log_streams(tee_err, err)
        sys.stdout, sys.stderr = out, err
        tee_out.finish()
        tee_err.finish()
        file.close()
        _folder = None
        if bad_args:
            shutil.rmtree(folder)
        else:
            meta.update(_notes, seconds=round(time.perf_counter() - t0, 1), exit_code=code, status=status)
            profile: Optional[str] = meta.get("profile")
            if profile and not (named := folder.with_name(f"{folder.name}_{profile}")).exists():
                folder = folder.rename(named)
            (folder / "meta.json").write_text(
                mask(json.dumps(meta, ensure_ascii=False, indent=2, default=str)) + "\n", encoding="utf-8")
            _append_index(base, folder.name, meta)
            print(f"\nKayıt: {folder}")
