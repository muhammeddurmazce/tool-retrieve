"""
Ölçüm sızıntısı kontrolü: LLM'e giden örnek metinler eval metinleriyle örtüşüyor mu?

Bir eval sorgusunun (veya ona çok yakın bir cümlenin, adın, tarihin, adresin)
prompt'ta ya da araç örneklerinde geçmesi, modelin o sorgunun cevabını önceden
görmesi demektir. O zaman ölçülen şey genelleme değil ezberdir.

Kaynak kodu import edilmez, AST ile okunur (bağımlılık gerekmez).

LLM'e giden metinler üç türe ayrılır:
  örnek        Prompt'lardaki örnekler ve araç örnek cümleleri (TOOL_EXAMPLES).
               Araç örnekleri retriever indeksine de girer.
  prompt       Prompt'ların geri kalanı (kural metinleri, alan açıklamaları).
  tanım        Ajanın/aracın ne yaptığını anlatan metinler: AGENT_DIRECTORY_PROMPT,
               ajan uzmanlık metinleri, araç docstring'leri ve not_for notları.
               İşlev adları ("ofis dışı otomatik yanıt") eval sorgularında doğal
               olarak geçer; bu yüzden tanımlarda yalnızca ayırt edici terimler aranır.

Eval metinleri: eval_retrieval.py (LABELED=dev, HELDOUT=heldout, HELDOUT2=heldout2, SCENARIOS),
eval_planner.py (_dev_set, _heldout_set) eval_multiturn.py (CONVERSATIONS)
ve eval_partial.py (SCENARIOS).

Kontroller (metinler Türkçe küçük harfe çevrilir, noktalama atılır):
  n-gram         örnek: ortak 3 kelimelik dizi; prompt: ortak 4 kelimelik dizi.
                 (En az 2 kelimesi durak kelimesi olmamalı.)
  terim          örnek+prompt+tanım: e-posta adresi, kayıt kodu (PO-8810), ISO tarih,
                 saat, plaka, 3+ haneli sayı (yıl hariç).
  özel ad        örnek+prompt: eval'de büyük harfle yazılmış özel ad (Ayşe, Galata),
                 araç tanımlarında geçmiyorsa.
  kapsam dışı    örnek+prompt+tanım: kapsam dışı eval sorgularına özgü kelimeler
                 (restoran, CRM, Jira, zam ...). Araç tanımlarında veya kapsam içi
                 eval sorgularında geçen kelimeler ve GENERIC listesi sayılmaz;
                 karışık mesajlarda kapsam dışı kısım EXTRA_OOS_TERMS ile verilir.
  yeniden ifade  örnek: en az 3 ortak içerik kökü (ilk 5 harf) ve küçük kümenin
                 en az %60'ı ortak.

Kullanım:
    python evals/check_leakage.py              # tüm eşleşmeler
    python evals/check_leakage.py --summary    # yalnızca sayılar
    python evals/check_leakage.py --strict     # araç örneklerindeki işlev adı örtüşmeleri de sayılır
    python evals/check_leakage.py --root DIR   # başka bir klasördeki dosyaları tara (ör. eski sürüm)
Çıkış kodu: eşleşme yoksa 0, varsa 1.
"""

import argparse
import ast
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
EVALS_DIR = "evals"

PROMPT_FILES = ["assistant.py", "specialized_agent.py", "retriever.py"]
TOOLS_FILE = "tools_pool.py"

# (dosya, değişken/fonksiyon adı) -> set etiketi
EVAL_SOURCES = {
    ("eval_retrieval.py", "LABELED"): "retrieval/dev",
    ("eval_retrieval.py", "HELDOUT"): "retrieval/heldout",
    ("eval_retrieval.py", "HELDOUT2"): "retrieval/heldout2",
    ("eval_retrieval.py", "SCENARIOS"): "senaryo",
    ("eval_planner.py", "_dev_set"): "planner/dev",
    ("eval_planner.py", "_heldout_set"): "planner/heldout",
    ("eval_multiturn.py", "CONVERSATIONS"): "çok turlu",
    ("eval_partial.py", "SCENARIOS"): "kısmi başarı",
}

# Prompt dosyalarında "tanım" sayılan kapsamlar (ne yapıldığını anlatır, örnek değildir).
# WEEKDAYS_TR: takvim tablosu; prompt'a yalnızca bugünün gün adı girer, örnek cümle değildir.
DEFINITION_SCOPES = {"AGENT_DIRECTORY_PROMPT", "build_agent_registry", "WEEKDAYS_TR"}
# Bu kapsamlardaki bütün string'ler örnektir (planlayıcının JSON örneği).
EXAMPLE_SCOPES = {"_plan_format_rules"}

STOPWORDS = {
    "ve", "ile", "için", "bir", "bu", "şu", "da", "de", "mi", "mı", "mu", "mü",
    "ya", "ne", "çok", "daha", "en", "gibi", "olarak", "veya", "ise", "ki",
    "beni", "bana", "benim", "ben", "sen", "o", "her", "tüm", "ama", "sonra",
    "ayrıca", "bunu", "onu", "ona", "kadar", "olan", "var", "yok", "ın", "in",
    "un", "ün", "a", "e", "ı", "i", "ye", "yi", "yı", "nın", "nin", "ni", "nı",
    "dan", "den", "tan", "ten", "la", "le", "dır", "dir",
}

# Kapsam dışı sorgularda geçen ama herhangi bir işe özgü olmayan kelimeler.
GENERIC = {
    "yap", "yapma", "yapmak", "yapar", "söyle", "anlat", "nasıl", "nedir", "bul",
    "olacak", "istiyorum", "lazım", "bugün", "yarın", "akşam", "sabah", "hangisi",
    "nerede", "kaç", "yeni", "bir", "aç", "ekle", "kaydet", "kaydı", "belirle",
    "ne", "durumda", "için", "bana", "benim", "en", "sevdiğin", "yakın", "merhaba", "neler",
    "ocak", "şubat", "mart", "nisan", "mayıs", "haziran", "temmuz", "ağustos", "eylül",
    "ekim", "kasım", "aralık",
    # Prompt'larda başka anlamda geçen genel kelimeler ("kısa ifade", "tarif ederek", "çevir").
    "kısa", "çevir", "tarif", "sonuçlarını", "sonuç",
}

# Karışık mesajlarda (bir kısmı kapsam içi) kapsam dışı kısmın kelimeleri. Bunlar
# otomatik çıkarılamaz, çünkü mesajın kapsam içi kısmıyla aynı metindedir.
EXTRA_OOS_TERMS = {"zam", "crm", "jira", "kreş", "pivot", "excel", "restoran", "tutanak"}


# ---------------------------------------------------------------------------
# Metin normalleştirme
# ---------------------------------------------------------------------------

def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


_EMAIL_RX = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def words(text: str) -> List[str]:
    """Küçük harf, noktalama yerine boşluk (e-posta adresleri ayrı terimdir)."""
    return re.findall(r"[^\W_]+", tr_lower(_EMAIL_RX.sub(" ", text)))


def ngrams(tokens: List[str], n: int) -> Set[Tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def content_stems(text: str) -> Set[str]:
    return {w[:5] for w in words(text) if w not in STOPWORDS and len(w) > 2 and not w.isdigit()}


_PATTERNS = [
    ("e-posta", _EMAIL_RX),
    ("kod", re.compile(r"\b[A-ZÇĞİÖŞÜ]{1,5}-\d{2,}\b")),
    ("tarih", re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
    ("saat", re.compile(r"\b\d{1,2}:\d{2}\b")),
    ("plaka", re.compile(r"\b\d{2}\s?[A-ZÇĞİÖŞÜ]{1,3}\s?\d{2,4}\b")),
    ("sayı", re.compile(r"(?<![\w-])(?:\d{1,3}(?:[.,]\d{3})+|\d{3,})(?![\w-])")),
]


def pattern_terms(text: str) -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    for kind, rx in _PATTERNS:
        for m in rx.findall(text):
            value = tr_lower(m.strip())
            if kind == "sayı" and re.fullmatch(r"(19|20)\d\d", value):
                continue   # yıl tek başına ayırt edici değil; tarih ayrıca aranır
            out.add((kind, value))
    return out


def capitalized(text: str) -> Set[str]:
    """Büyük harfle başlayan kelimeler (kesme işaretinden önceki kısım), küçük harfle."""
    return {tr_lower(t) for t in re.findall(r"[^\W\d_][^\W_]*", _EMAIL_RX.sub(" ", text))
            if t[0].isupper() and len(t) >= 3}


# ---------------------------------------------------------------------------
# AST ile metin toplama
# ---------------------------------------------------------------------------

@dataclass
class Snippet:
    text: str
    kind: str        # örnek | prompt | tanım
    where: str       # dosya:satır (kapsam)


def _str_parts(node: ast.AST) -> List[str]:
    """Constant str veya f-string'in sabit parçaları (ara değerler ayraç olur)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        parts, cur = [], ""
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                cur += v.value
            else:
                parts.append(cur)
                cur = ""
        parts.append(cur)
        return [p for p in parts if p.strip()]
    return []


def _is_logger_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in {"logger", "logging"}
    )


def _decorator_names(fn: ast.AST) -> Set[str]:
    names = set()
    for d in getattr(fn, "decorator_list", []):
        target = d.func if isinstance(d, ast.Call) else d
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Attribute):
            names.add(target.attr)
    return names


# Kural metinlerindeki örnekler: tırnak içi, "ör. ..." parantezi, "Yanlış:/Doğru:".
_EXAMPLE_RX = [
    re.compile(r"\"([^\"\n]{3,})\""),
    re.compile(r"“([^”\n]{3,})”"),
    re.compile(r"\((?:ör\.|örn\.|Ör\.)\s*([^)]*)\)", re.DOTALL),
    re.compile(r"(?:Yanlış|Doğru|Örnek)\s*:\s*([^\n]+)"),
]


def _split_examples(text: str) -> List[str]:
    found: List[str] = []
    for rx in _EXAMPLE_RX:
        for m in rx.findall(text):
            found += [p.strip() for p in re.split(r"->|;|\" *, *\"", m) if p.strip()]
    return found


def collect_prompt_snippets(path: Path) -> List[Snippet]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: List[Snippet] = []
    skip: Set[int] = set()

    # Modül docstring'i ve @tool olmayan fonksiyonların docstring'leri LLM'e gitmez.
    if tree.body and isinstance(tree.body[0], ast.Expr) and _str_parts(tree.body[0].value):
        skip.add(id(tree.body[0].value))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and "tool" not in _decorator_names(node):
                skip.add(id(node.body[0].value))
        if _is_logger_call(node):
            for sub in ast.walk(node):
                skip.add(id(sub))

    def add(text: str, kind: str, where: str) -> None:
        out.append(Snippet(text, kind, where))
        if kind == "prompt":
            for ex in _split_examples(text):
                out.append(Snippet(ex, "örnek", where))

    def visit(node: ast.AST, scope: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = node.name
            if "tool" in _decorator_names(node):
                doc = ast.get_docstring(node)
                if doc:
                    add(doc, "prompt", f"{path.name}:{node.lineno} ({node.name})")
                    skip.add(id(node.body[0].value))
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            scope = node.targets[0].id if scope == "<modül>" else scope
        if id(node) in skip:
            return
        parts = _str_parts(node)
        if parts:
            if scope in DEFINITION_SCOPES:
                kind = "tanım"
            elif scope in EXAMPLE_SCOPES:
                kind = "örnek"
            else:
                kind = "prompt"
            for p in parts:
                add(p, kind, f"{path.name}:{node.lineno} ({scope})")
            return
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, "<modül>")
    return out


def collect_tool_snippets(path: Path) -> List[Snippet]:
    """Araç örnekleri (örnek), docstring ve not_for (tanım). Sahte araç çıktıları
    ancak araç çağrıldıktan sonra görülür; ölçülen kararı etkilemez, alınmaz."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: List[Snippet] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        reg = next((d for d in node.decorator_list
                    if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "register_tool"), None)
        if reg is None:
            continue
        if len(reg.args) > 1 and isinstance(reg.args[1], ast.List):
            for el in reg.args[1].elts:
                for p in _str_parts(el):
                    out.append(Snippet(p, "araç-örneği", f"{path.name}:{el.lineno} ({node.name})"))
        for kw in reg.keywords:
            if kw.arg == "not_for":
                for p in _str_parts(kw.value):
                    out.append(Snippet(p, "tanım", f"{path.name}:{kw.value.lineno} ({node.name})"))
        doc = ast.get_docstring(node)
        if doc:
            out.append(Snippet(doc, "tanım", f"{path.name}:{node.lineno} ({node.name})"))
    return out


@dataclass
class EvalText:
    text: str
    set_name: str
    line: int
    scope: str       # "in" | "out" | "mixed" | "chat"


def _top_level(tree: ast.Module, name: str) -> Optional[ast.AST]:
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(tgt, ast.Name) and tgt.id == name:
                return node
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def collect_eval_texts() -> List[EvalText]:
    out: List[EvalText] = []
    for (fname, name), label in EVAL_SOURCES.items():
        path = ROOT / EVALS_DIR / fname
        if not path.exists():       # --root ile taranan eski sürümlerde betikler kök klasördedir
            path = ROOT / fname
        tree = ast.parse(path.read_text(encoding="utf-8"))
        node = _top_level(tree, name)
        if node is None:
            print(f"UYARI: {fname} içinde '{name}' bulunamadı", file=sys.stderr)
            continue
        got = False
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Dict):
                continue
            d = {k.value: v for k, v in zip(sub.keys, sub.values) if isinstance(k, ast.Constant)}
            text_node = d.get("query") or d.get("q")
            if text_node is None:
                continue
            texts = _str_parts(text_node)
            if "q" in d:   # planlayıcı
                acts = d.get("actions")
                empty = isinstance(acts, ast.List) and not acts.elts
                scope = "chat" if "chat" in d else ("out" if empty else "in")
            else:          # senaryo
                must = d.get("must")
                no_must = isinstance(must, ast.Call) or (isinstance(must, ast.Set) and not must.elts)
                scope = ("out" if no_must else "mixed") if "no_writes" in d else ("chat" if "no_tools" in d else "in")
            for t in texts:
                out.append(EvalText(t, label, text_node.lineno, scope))
                got = True
        if not got:
            # (sorgu, beklenen araç) demetleri
            for sub in ast.walk(node):
                if isinstance(sub, ast.Tuple) and len(sub.elts) == 2:
                    exp = sub.elts[1]
                    scope = "out" if isinstance(exp, ast.Constant) and exp.value is None else "in"
                    for p in _str_parts(sub.elts[0]):
                        out.append(EvalText(p, label, sub.lineno, scope))
    return out


# ---------------------------------------------------------------------------
# Karşılaştırma
# ---------------------------------------------------------------------------

@dataclass
class Match:
    check: str
    eval_text: EvalText
    snippet: Snippet
    detail: str


def _prefix_hit(term: str, vocab: Set[str]) -> bool:
    """Türkçe ekler için: sözlükte terimle başlayan bir kelime var mı?"""
    return any(w.startswith(term) for w in vocab)


def run_checks(strict: bool = False) -> Tuple[List[Match], List[Snippet], List[EvalText]]:
    snippets: List[Snippet] = []
    for f in PROMPT_FILES:
        snippets += collect_prompt_snippets(ROOT / f)
    snippets += collect_tool_snippets(ROOT / TOOLS_FILE)
    evals = collect_eval_texts()

    # İşlev sözlüğü: araçların ve ajanların ne yaptığını anlatan tanım metinlerinin
    # kökleri. Araç örneğiyle eval sorgusu yalnızca bu sözlükteki kelimeleri
    # paylaşıyorsa ("toplantı odası rezervasyonu") ortak olan şey işlevin adıdır.
    func_stems: Set[str] = set()
    for s in snippets:
        if s.kind == "tanım":
            func_stems |= {w[:5] for w in words(s.text)}
    # Araç sözlüğü: sistemin yapabildiği işlerin kökleri (tanım + araç örnekleri).
    tool_stems = set(func_stems)
    for s in snippets:
        if s.kind == "araç-örneği":
            tool_stems |= {w[:5] for w in words(s.text)}

    in_scope_words: Set[str] = set()
    for e in evals:
        if e.scope == "in":
            in_scope_words |= set(words(e.text))
    oos_terms: Set[str] = set(EXTRA_OOS_TERMS)
    for e in evals:
        if e.scope != "out":
            continue
        for w in words(e.text):
            if (w in STOPWORDS or w in GENERIC or len(w) < 3 or w.isdigit()
                    or w[:5] in tool_stems or w in in_scope_words):
                continue
            oos_terms.add(w)

    def term_hit(term: str, vocab: Set[str]) -> bool:
        # Kısa terimlerde ön ek eşleşmesi yanıltır ("zam" -> "zaman").
        return term in vocab if len(term) <= 4 else _prefix_hit(term, vocab)

    matches: List[Match] = []
    prepared = []
    for s in snippets:
        toks = words(s.text)
        n = 4 if s.kind == "prompt" else 3
        prepared.append((s, n, ngrams(toks, n), pattern_terms(s.text), set(toks), content_stems(s.text)))

    for e in evals:
        etoks = words(e.text)
        e_grams = {3: ngrams(etoks, 3), 4: ngrams(etoks, 4)}
        e_patterns = pattern_terms(e.text)
        e_names = {c for c in capitalized(e.text)
                   if c not in STOPWORDS and c not in GENERIC and c[:5] not in tool_stems}
        e_oos = {t for t in oos_terms if term_hit(t, set(etoks))}
        e_content = content_stems(e.text)
        for s, n, grams, pats, toks, s_content in prepared:
            if s.kind in {"prompt", "örnek", "araç-örneği"}:
                common = {g for g in e_grams[n] & grams if sum(w not in STOPWORDS for w in g) >= 2}
                if s.kind == "araç-örneği" and not strict:
                    common = {g for g in common
                              if any(w not in STOPWORDS and w[:5] not in func_stems for w in g)}
                if common:
                    matches.append(Match(f"{n}-gram", e, s, ", ".join(sorted(" ".join(g) for g in common))))
            if s.kind in {"prompt", "örnek"}:
                names = {nm for nm in e_names if term_hit(nm, toks)}
                if names:
                    matches.append(Match("özel ad", e, s, ", ".join(sorted(names))))
            shared_pats = e_patterns & pats
            if shared_pats:
                matches.append(Match("terim", e, s, ", ".join(f"{k}:{v}" for k, v in sorted(shared_pats))))
            oos = {t for t in e_oos if term_hit(t, toks)}
            if oos:
                matches.append(Match("kapsam dışı terim", e, s, ", ".join(sorted(oos))))
            shared = s_content & e_content
            if s.kind == "örnek":
                if len(shared) >= 3 and len(shared) >= 0.6 * min(len(s_content), len(e_content)):
                    matches.append(Match("yeniden ifade", e, s, ", ".join(sorted(shared))))
            elif s.kind == "araç-örneği" and len(s_content) >= 3:
                # Neredeyse kopya: araç örneğinin içerik köklerinin en az %80'i eval metninde.
                distinctive = shared - func_stems
                if len(shared) >= 3 and len(shared) >= 0.8 * len(s_content) and (distinctive or strict):
                    matches.append(Match("kopya", e, s, ", ".join(sorted(shared))))
    return matches, snippets, evals


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", action="store_true", help="Yalnızca sayıları yaz")
    parser.add_argument("--root", default=None,
                        help="Dosyaların okunacağı klasör (varsayılan: deponun kök klasörü)")
    parser.add_argument("--strict", action="store_true",
                        help="Araç örneklerinde işlev adından oluşan ortak n-gram'ları da say")
    args = parser.parse_args(argv)
    if args.root:
        global ROOT
        ROOT = Path(args.root).resolve()

    matches, snippets, evals = run_checks(strict=args.strict)

    # Aynı eval metni ve aynı yer için tekrarları birleştir.
    uniq: Dict[Tuple[str, str, str, str, str], Match] = {}
    for m in matches:
        uniq.setdefault((m.eval_text.set_name, m.eval_text.text, m.check, m.snippet.where, m.detail), m)
    matches = list(uniq.values())

    by_eval: Dict[Tuple[str, str], List[Match]] = defaultdict(list)
    for m in matches:
        by_eval[(m.eval_text.set_name, m.eval_text.text)].append(m)

    if not args.summary:
        for (set_name, text), ms in sorted(by_eval.items()):
            print(f"[{set_name}] {text!r}")
            for m in sorted(ms, key=lambda m: (m.check, m.snippet.where)):
                print(f"    {m.check:<18} {m.snippet.kind:<11} {m.snippet.where}: {m.detail}")
        print()

    totals: Dict[str, int] = defaultdict(int)
    for m in matches:
        totals[m.check] += 1
    # Sayım mesaj başınadır: f-string'li bir mesaj (ör. göreli tarihli) birden fazla
    # sabit parçaya bölünerek taranır ama tek mesaj sayılır.
    messages = {(e.set_name, e.line) for e in evals}
    hit_messages = {(m.eval_text.set_name, m.eval_text.line) for m in matches}
    per_set_total: Dict[str, int] = defaultdict(int)
    for set_name, _ in messages:
        per_set_total[set_name] += 1
    per_set_hit: Dict[str, int] = defaultdict(int)
    for set_name, _ in hit_messages:
        per_set_hit[set_name] += 1

    kinds = defaultdict(int)
    for s in snippets:
        kinds[s.kind] += 1
    print("### Sızıntı özeti")
    print(f"  Taranan LLM metni: {len(snippets)} parça ({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))})")
    print(f"  Taranan eval metni: {len(messages)} mesaj ({len(evals)} parça)")
    print(f"  Eşleşme toplamı: {len(matches)}")
    for k in sorted(totals):
        print(f"    {k:<18} {totals[k]}")
    print(f"  Etkilenen eval metni: {len(hit_messages)}")
    for k in sorted(per_set_total):
        print(f"    {k:<18} {per_set_hit.get(k, 0)}/{per_set_total[k]}")
    return 1 if matches else 0


if __name__ == "__main__":
    sys.exit(main())
