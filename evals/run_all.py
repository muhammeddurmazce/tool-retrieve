"""
Genel ölçüm: iki profili bütün eval'lerde koşar ve tek bir karşılaştırma tablosu yazar.

    python evals/run_all.py --check             # yalnızca sunucu denetimi (birkaç kısa çağrı)
    python evals/run_all.py --quick             # hızlı deneme: her eval'den birkaç öğe, 1 tekrar
    python evals/run_all.py --repeat 3          # tam ölçüm
    python evals/run_all.py --only kismi,cok    # yalnızca seçilen adımlar

Adımlar: kismi (eval_partial), cok (eval_multiturn), senaryo (eval_retrieval --scenarios),
toparlanma (eval_replan), planlayici (eval_planner dev; plan profilden etkilenmediği için bir kez).
Heldout setleri koşulmaz. Her adımdan önce sunucu yoklanır; yanıt yoksa ölçüm durur ve o ana kadarki
sonuçlar yazılır. Rapor: eval_runs/<zaman>_karsilastirma.md
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import run_log  # noqa: E402

STEPS = ("kismi", "cok", "senaryo", "toparlanma", "planlayici")
TITLES = {"kismi": "Kısmi başarı", "cok": "Çok turlu konuşma", "senaryo": "Uçtan uca senaryolar",
          "toparlanma": "Yanlış ajandan toparlanma", "planlayici": "Planlayıcı (dev)"}


async def preflight(timeout: float) -> Optional[str]:
    """Sunucu hazır mı? Sorun varsa nedeni (adresler maskelenmiş), yoksa None."""
    from langchain_core.tools import tool
    from config import get_embeddings, get_main_llm, get_router_llm

    @tool
    def yoklama(deger: str) -> str:
        """Verilen değeri kaydeder."""
        return deger

    step = ""
    try:
        step = "sohbet modeli"
        await asyncio.wait_for(get_router_llm().ainvoke("Yalnızca 'tamam' yaz."), timeout)
        step = "araç çağrısı"
        out = await asyncio.wait_for(
            get_main_llm().bind_tools([yoklama]).ainvoke("yoklama aracını deger='a' ile çağır."), timeout)
        if not out.tool_calls:
            return "araç çağrısı: model aracı çağırmadı"
        step = "embedding"
        await asyncio.wait_for(get_embeddings().aembed_query("deneme"), timeout)
    except Exception as exc:
        return run_log.mask(f"{step}: {type(exc).__name__}: {exc}")[:300]
    return None


def commands(step: str, profiles: List[str], repeat: int, quick: bool) -> List[Tuple[str, List[str]]]:
    """(profil veya '', komut)."""
    def cmd(script: str, *extra: str) -> List[str]:
        return [f"evals/{script}", "--repeat", str(repeat), *extra]

    if step == "kismi":
        return [("", cmd("eval_partial.py", "--profiles", ",".join(profiles), *(["--only", "a,b,f"] if quick else [])))]
    if step == "planlayici":
        return [("", cmd("eval_planner.py", "--set", "dev", *(["--queries", "1,2,3"] if quick else [])))]
    script, extra, subset = {
        "cok": ("eval_multiturn.py", [], ["--only", "a,j"]),
        "senaryo": ("eval_retrieval.py", ["--scenarios"], ["--only", "1,3"]),
        "toparlanma": ("eval_replan.py", [], ["--queries", "1,2"]),
    }[step]
    return [(p, cmd(script, *extra, "--profile", p, *(subset if quick else []))) for p in profiles]


def run_step(argv: List[str], base: Path) -> Optional[Dict[str, Any]]:
    """Eval'i çalıştırır, yazdığı meta.json'ı döndürür."""
    before = {p.name for p in base.iterdir()} if base.exists() else set()
    print(f"\n{'=' * 90}\n$ python {' '.join(argv)}\n{'=' * 90}", flush=True)
    subprocess.run([sys.executable, *argv], cwd=ROOT, env=dict(os.environ, EVAL_RUNS_DIR=str(base)))
    new = sorted(p for p in base.iterdir() if p.name not in before and (p / "meta.json").exists())
    if not new:
        return None
    return dict(json.loads((new[-1] / "meta.json").read_text(encoding="utf-8")), folder=new[-1].name)


def _ratio(text: str) -> Tuple[int, int]:
    ok, total = str(text).split("/")
    return int(ok), int(total)


def table(step: str, metas: Dict[str, Dict[str, Any]], profiles: List[str]) -> List[str]:
    """Adımın öğe başına tablosu. per_item: 'öğe' veya 'öğe | sütun' -> 'k/n'."""
    cells: Dict[str, Dict[str, str]] = {}
    for profile, meta in metas.items():
        for item, value in meta.get("per_item", {}).items():
            if step == "kismi":
                item, column = item.rsplit(" | ", 1)
            else:
                column = profile or profiles[0]
                item = item.rsplit(" | ", 1)[0] if step == "toparlanma" else item
            cells.setdefault(item, {})[column] = value
    columns = [p for p in profiles if any(p in row for row in cells.values())]
    lines = [f"\n## {TITLES[step]}\n", "| Öğe | " + " | ".join(columns) + " | |", "|---" * (len(columns) + 2) + "|"]
    totals = {c: [0, 0] for c in columns}
    for item, row in cells.items():
        for c in columns:
            if c in row:
                ok, n = _ratio(row[c])
                totals[c][0] += ok
                totals[c][1] += n
        mark = ""
        if len(columns) == 2 and all(c in row for c in columns):
            a, b = (_ratio(row[c]) for c in columns)
            rate = [x[0] / x[1] if x[1] else 0.0 for x in (a, b)]
            mark = "iyileşti" if rate[1] > rate[0] else "geriledi" if rate[1] < rate[0] else ""
        lines.append(f"| {item.replace('|', '/')} | " + " | ".join(row.get(c, "-") for c in columns) + f" | {mark} |")
    lines.append("| **Toplam** | " + " | ".join(f"**{totals[c][0]}/{totals[c][1]}**" for c in columns) + " | |")
    if step == "kismi" and metas:
        metrics = next(iter(metas.values())).get("metrics", {})
        if metrics:
            lines += ["", "| Ölçü | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
            lines += [f"| {k} | " + " | ".join(str(metrics[c][k]) for c in columns) + " |" for k in metrics[columns[0]]]
    lines += ["", *(f"- {p or 'ortak'}: {m['status']}, {m['seconds']:.0f} sn, `{m['folder']}`" for p, m in metas.items())]
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Bütün eval'leri iki profille koşar")
    parser.add_argument("--profiles", default="yeni,kismi")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--only", default=None, help=f"virgülle ayrılmış adımlar: {', '.join(STEPS)}")
    parser.add_argument("--quick", action="store_true", help="her eval'den birkaç öğe, 1 tekrar")
    parser.add_argument("--check", action="store_true", help="yalnızca sunucuyu yokla")
    parser.add_argument("--timeout", type=float, default=120.0, help="yoklama çağrısı için üst sınır (sn)")
    args = parser.parse_args(argv)

    steps = [s.strip() for s in args.only.split(",")] if args.only else list(STEPS)
    if any(s not in STEPS for s in steps):
        print(f"Bilinmeyen adım: {args.only} (seçenekler: {', '.join(STEPS)})")
        return 2
    problem = asyncio.run(preflight(args.timeout))
    if problem:
        print(f"Sunucu hazır değil -> {problem}")
        return 1
    print("Sunucu hazır: sohbet, araç çağrısı ve embedding çalışıyor.")
    if args.check:
        return 0

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    repeat = 1 if args.quick else max(1, args.repeat)
    base = ROOT / os.getenv("EVAL_RUNS_DIR", run_log.DEFAULT_DIR)
    base.mkdir(parents=True, exist_ok=True)
    started, t0 = datetime.now(), time.perf_counter()
    report = base / f"{started:%Y-%m-%d_%H%M%S}_karsilastirma.md"
    head = [f"# Karşılaştırma: {' / '.join(profiles)}", "",
            f"- Başlangıç: {started:%Y-%m-%d %H:%M}, tekrar: {repeat}{' (hızlı deneme)' if args.quick else ''}",
            f"- Commit: {run_log._git('rev-parse', '--short', 'HEAD')} ({run_log._git('rev-parse', '--abbrev-ref', 'HEAD')})"]
    body: List[str] = []
    stopped = ""
    for n, step in enumerate(steps):
        metas: Dict[str, Dict[str, Any]] = {}
        for k, (profile, cmd) in enumerate(commands(step, profiles, repeat, args.quick)):
            if n or k:
                problem = asyncio.run(preflight(args.timeout))
                if problem:
                    stopped = f"{TITLES[step]} {profile} öncesinde sunucu yanıt vermedi: {problem}"
                    break
            meta = run_step(cmd, base)
            if meta is None:
                body.append(f"\n**{TITLES[step]} {profile}: sonuç yazılmadı.**")
            else:
                metas[profile] = meta
        if metas:
            body += table(step, metas, profiles)
        state = [f"- Süre: {(time.perf_counter() - t0) / 60:.1f} dk", *([f"- **Yarıda kaldı:** {stopped}"] if stopped else [])]
        report.write_text("\n".join(head + state + body) + "\n", encoding="utf-8")   # her adımda güncellenir
        if stopped:
            break
    print("\n" + report.read_text(encoding="utf-8"))
    print(f"Rapor: {report}")
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
