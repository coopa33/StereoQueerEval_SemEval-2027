"""Macro-F1 summary of the comparison tables, grouped by comparison type, with the organisers' Qwen 7B baseline.
From the repo root (pdflatex; <out> also gets the .tex, .aux and .log):
    python scripts/macro_pdf.py outputs/tables/tex <out>           # <out>/macro_f1.pdf
    python scripts/macro_pdf.py outputs/tables/tex <out> --pages   # <out>/macro_f1_pages.pdf: a section per page
"""
import re
import subprocess
import sys
from pathlib import Path

tables, out = Path(sys.argv[1]), Path(sys.argv[2])
LANGS = ["EN", "IT", "NL"]
SUBTASKS = {"a": "Subtask A (stereotype)", "b": "Subtask B (hate speech)", "c": "Subtask C (target)"}
SECTIONS = [
    ("Zero-shot vs fine-tuned", "finetuned", "abc"),
    ("Zero-shot vs few-shot", "fewshot", "abc"),
    ("Context injection", "context", "abc"),
    ("Context injection with decoders", "context-dec", "abc"),
    ("Model design", "models", "c"),
    ("Two steps with context (fine-tuned Bert)", "twostep-context", "b"),
]
# Qwen2.5-7B-Instruct (zero-shot), github.com/StereoQueerEval/StereoQueerEval_SemEval-2027 README
BASELINE = r"Qwen2.5-7B-Instruct (zero-shot)$^\dagger$"
BASE = {
    "a": {"EN": 0.6833, "IT": 0.6353, "NL": 0.6254, "FA": 0.5584},
    "b": {"EN": 0.4418, "IT": 0.5033, "NL": 0.4515, "FA": 0.4219},
    "c": {"EN": 0.4479, "IT": 0.4531, "NL": 0.4403, "FA": 0.3446},
}
DEC = {"a": "context-llama", "b": "context-llama", "c": "context-gen_llama"}  # tables of "context-dec"
PAIRS = ("twostep-context",)  # tables of pairs: one vs two steps
OURS = "-ours"  # suffix for our own Qwen runs
NOISE = 0.03  # a retrained model differs by up to about this much (two chain_bert runs with the same training)
MODES = ["append", "concat", "embed", "enhance"]
SHORT = {"one step": "1 step", "two steps": "2 steps"}  # column headers of the pair tables
CTXS = [(r"yt\_title", "title"), (r"yt\_description", "description")]
MODEL = {("context", "a"): r"\texttt{ctx\_bert}", ("context", "b"): r"\texttt{ctx\_bert}",
         ("context", "c"): r"\texttt{ctx\_chain\_bert} (hard)", ("context-dec", "a"): r"\texttt{ctx\_llama}",
         ("context-dec", "b"): r"\texttt{ctx\_llama}", ("context-dec", "c"): r"\texttt{ctx\_gen\_llama}",
         ("twostep-context", "b"): r"fine-tuned Bert, one step vs two steps"}


def macro(path):
    """{label: macro-F1} from the file's first (summary) table; subtask C: target_identity (the last group)."""
    first = path.read_text().split(r"\end{table}")[0]
    lines = [l.strip() for l in first.splitlines()]
    head = next(l for l in lines if l.startswith("Model &"))
    col = [i for i, c in enumerate(head.rstrip("\\ ").split("&")) if c.strip() == r"macro\_f1"][-1]
    rows = {}
    for l in lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]:
        cells = [re.sub(r"\{\\scriptsize.*?\}", "", c).strip() for c in l.rstrip("\\ ").split("&")]
        label = cells[0] + ("" if "zeroshot" in cells[0] or "frozen" in cells[0] else "-finetuned")
        label = re.sub(r"(-\d+shot)-zeroshot", r"\1", label)  # few-shot runs: not zero-shot
        label = label.replace("-frozen", "-zeroshot")  # untuned encoders: no fine-tuning
        rows[label + (OURS if "qwen" in label else "")] = float(cells[col])
    return rows


def one_step(rows):
    """Without the two-step models: they have their own section."""
    return {r: v for r, v in rows.items() if "two\\_step" not in r}


def table(title, langs, data, base, split=False, rules=()):
    """data: {lang: {label: value}}; bold: best of our runs per column; the baseline below a rule."""
    best = {lang: max(data[lang].values()) for lang in langs}
    s = [r"\subsection*{" + title + "}", r"\begin{tabular}{l" + "c" * len(langs) + "}", r"\toprule",
         "Model & " + " & ".join(langs) + r" \\", r"\midrule"]
    for n, r in enumerate(data[langs[0]]):
        if (n == 1 and split) or n in rules:  # rules: a line before these rows
            s.append(r"\midrule")
        v = [data[lang][r] for lang in langs]
        s.append(r + " & " + " & ".join(rf"\textbf{{{x:.3f}}}" if x == best[l] else f"{x:.3f}" for x, l in zip(v, langs)) + r" \\")
    s += [r"\midrule", BASELINE + " & " + " & ".join(f"{base[l]:.3f}" for l in langs) + r" \\", r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(s)


def parse(label):
    """(variant, method, context) of a label in the context tables; method "none" without context."""
    method = next((m for m in MODES if f"-{m}-" in label), "none")
    ctx = next((c for c, _ in CTXS if c in label), None)
    variant = "two steps" if label.startswith(r"two\_step") else "hard" if "-hard-" in label else "one step"
    return variant, method, ctx


def num(x, bold=False):
    return rf"\textbf{{{x:.3f}}}" if bold else f"{x:.3f}"


def cells(data):
    """{(variant, method, context): {lang: value}}"""
    c = {}
    for lang, d in data.items():
        for r, v in d.items():
            c.setdefault(parse(r), {})[lang] = v
    return c


def grid(title, data, base, apart=()):
    """Context table: a row per method, title and description side by side per language (`apart` methods last,
    below a line); bold: best per language."""
    c = cells(data)
    variant = next(iter(c))[0]
    none = c[variant, "none", None]
    methods = [m for m in MODES if (variant, m, CTXS[0][0]) in c]
    methods = [m for m in methods if m not in apart] + [m for m in methods if m in apart]
    best = {lang: max(data[lang].values()) for lang in LANGS}
    s = [r"\subsection*{" + title + "}", r"\begin{tabular}{l" + "cc" * len(LANGS) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{lang}}}" for lang in LANGS) + r" \\",
         "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(LANGS))),
         "Method & " + " & ".join(["title", "description"] * len(LANGS)) + r" \\", r"\midrule",
         "no context & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{num(none[l], none[l] == best[l])}}}" for l in LANGS) + r" \\",
         r"\midrule"]
    for m in methods:
        if m in apart:
            s.append(r"\midrule")
        row = []
        for lang in LANGS:
            for ctx, _ in CTXS:
                v = c[variant, m, ctx][lang]
                row.append(num(v, v == best[lang]))
        s.append(m + " & " + " & ".join(row) + r" \\")
    s += [r"\midrule", BASELINE + " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{base[l]:.3f}}}" for l in LANGS) + r" \\",
          r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(s)


def pairs(title, data, base, names):
    """Pair table: a row per context option, per language the two variants `names`."""
    c = cells(data)
    best = {lang: max(data[lang].values()) for lang in LANGS}
    w = 1 + 2 * len(LANGS)
    s = [r"\subsection*{" + title + "}", r"\begin{tabular}{l" + "cc" * len(LANGS) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{lang}}}" for lang in LANGS) + r" \\",
         "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(LANGS))),
         "Context & " + " & ".join([SHORT.get(names[0], names[0]), SHORT.get(names[1], names[1])] * len(LANGS)) + r" \\", r"\midrule"]

    def row(label, m, ctx):
        out = []
        for lang in LANGS:
            a, b = c[names[0], m, ctx][lang], c[names[1], m, ctx][lang]
            out += [num(a, a == best[lang]), num(b, b == best[lang])]
        return label + " & " + " & ".join(out) + r" \\"

    s.append(row("no context", "none", None))
    for ctx, ctx_name in CTXS:
        s += [r"\midrule", rf"\multicolumn{{{w}}}{{l}}{{\emph{{video {ctx_name}}}}} \\"]
        s += [row(r"\quad " + m, m, ctx) for m in MODES]
    s += [r"\midrule", BASELINE + " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{base[l]:.3f}}}" for l in LANGS) + r" \\",
          r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(s)


def ranked(title, data, base):
    """Every combination, best mean over the languages first; grey: more than NOISE below the best mean;
    plain: fine-tuned Bert without context (the first variant)."""
    c = cells(data)
    mean = {k: sum(v[l] for l in LANGS) / len(LANGS) for k, v in c.items()}
    order = sorted(mean, key=mean.get, reverse=True)
    variants = list(dict.fromkeys(k[0] for k in c))
    plain = (variants[0], "none", None)
    best = {lang: max(c[k][lang] for k in c) for lang in LANGS} | {"mean": max(mean.values())}
    s = [r"\subsection*{" + title + "}", r"\begin{tabular}{rl" + "c" * len(LANGS) + "c}", r"\toprule",
         r"\# & Combination & " + " & ".join(LANGS) + r" & mean \\", r"\midrule"]
    for n, k in enumerate(order, 1):
        variant, m, ctx = k
        label = ", ".join(([variant] if len(variants) > 1 else []) + (["no context"] if m == "none" else [m, dict(CTXS)[ctx]]))
        label = rf"\emph{{{label} (plain)}}" if k == plain else label
        grey = mean[k] < best["mean"] - NOISE
        vals = [num(c[k][l], c[k][l] == best[l]) for l in LANGS] + [num(mean[k], mean[k] == best["mean"])]
        if grey:
            vals = [rf"\textcolor{{gray}}{{{v}}}" for v in vals]
            label = rf"\textcolor{{gray}}{{{label}}}"
        s.append(f"{n} & {label} & " + " & ".join(vals) + r" \\")
    bm = sum(base[l] for l in LANGS) / len(LANGS)
    s += [r"\midrule", " & " + BASELINE + " & " + " & ".join(f"{base[l]:.3f}" for l in LANGS) + f" & {bm:.3f}" + r" \\",
          r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(s)


MULTI = [(r"mt\_bert", r"\texttt{mt\_bert}"), (r"chain\_bert-hard-m1", r"\texttt{chain\_bert} (hard)"),
         (r"lp\_bert", r"\texttt{lp\_bert}")]  # multi-label, then multi-class (c-powerset tables)


def group_scores(path):
    """{model: {(group, metric): value}} from the file's first (summary) table."""
    lines = [l.strip() for l in path.read_text().split(r"\end{table}")[0].splitlines()]
    head = next(i for i, l in enumerate(lines) if l.startswith("Model &"))
    groups = re.findall(r"\\multicolumn\{(\d+)\}\{c\}\{(.*?)\}", lines[head - 2])
    names = ["", ""] + [g for k, g in groups for _ in range(int(k))]
    metrics = [c.strip() for c in lines[head].rstrip("\\ ").split("&")]
    rows = {}
    for l in lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]:
        c = [re.sub(r"\{\\scriptsize.*?\}", "", x).strip() for x in l.rstrip("\\ ").split("&")]
        rows[c[0]] = {(names[i], metrics[i]): float(c[i]) for i in range(2, len(c))}
    return rows


def multi(title, cols):
    """Multi-label vs multi-class: a row per model, per language the columns `cols` ((group, metric, header));
    bold: best per column."""
    d = {lang: group_scores(tables / f"c-powerset_{lang}.tex") for lang in LANGS}
    keys = [(lang, g, m) for lang in LANGS for g, m, _ in cols]
    val = lambda r, k: d[k[0]][r][k[1:]]
    best = {k: max(val(r, k) for r, _ in MULTI) for k in keys}
    n, w = len(cols), 1 + len(cols) * len(LANGS)
    s = [r"\subsection*{" + title + "}", r"{\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{l" + "c" * (w - 1) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{lang}}}" for lang in LANGS) + r" \\",
         "".join(rf"\cmidrule(lr){{{2 + n * i}-{1 + n * (i + 1)}}}" for i in range(len(LANGS))),
         "Model & " + " & ".join([h for _, _, h in cols] * len(LANGS)) + r" \\", r"\midrule",
         rf"\multicolumn{{{w}}}{{l}}{{\emph{{multi-label}}}} \\"]
    for r, name in MULTI:
        if r == MULTI[-1][0]:
            s += [r"\midrule", rf"\multicolumn{{{w}}}{{l}}{{\emph{{multi-class (label powerset)}}}} \\"]
        s.append(r"\quad " + name + " & " + " & ".join(num(val(r, k), val(r, k) == best[k]) for k in keys) + r" \\")
    s += [r"\bottomrule", r"\end{tabular}}", ""]
    return "\n".join(s)


PAGES = "--pages" in sys.argv  # every comparison section starts on a new page
parts, heads = [], []


def add(head, tab, small=False):
    """One results table, under its section's heading (on a new page with PAGES; `small`: footnotesize there)."""
    if head not in heads:
        heads.append(head)
        parts.append(("\\clearpage\n" if PAGES else "") + "\\section*{" + head + "}")
    parts.append("{\\footnotesize\n" + tab + "}" if PAGES and small else tab)


for i, (name, key, subtasks) in enumerate(SECTIONS, 1):
    head = f"{i}. {name}"
    for t in subtasks:
        data = {lang: macro(tables / f"{t}-{DEC[t] if key == 'context-dec' else key}_{lang}.tex") for lang in LANGS}
        title = f"{SUBTASKS[t]}: {MODEL.get((key, t), '')}"
        if key == "context":
            add(head, grid(title, data, BASE[t]), small=True)
        elif key == "context-dec":  # concat (cls head) has no LM-head counterpart: below a line
            data = {lang: {r: v for r, v in d.items() if r != "llama-finetuned"} for lang, d in data.items()}
            add(head, grid(title, data, BASE[t], apart=("concat",)), small=True)
        elif key in PAIRS:
            add(head, pairs(title, data, BASE[t], ("one step", "two steps")), small=True)
        else:
            if key == "models":  # lp_bert (label powerset, section 23) next to the other designs
                data = {lang: d | {"lp\\_bert-finetuned": macro(tables / f"c-powerset_{lang}.tex")["lp\\_bert-finetuned"]}
                        for lang, d in data.items()}
            add(head, table(SUBTASKS[t], LANGS, one_step(data), BASE[t]))
# Multi-label vs multi-class (subtask C, fine-tuned Bert): macro-F1 per part
head = f"{len(SECTIONS) + 1}. Multi-label vs multi-class (subtask C, fine-tuned Bert)"
add(head, multi("Macro-F1 per part", [("target", r"macro\_f1", "target"), ("identity", r"macro\_f1", "identity"),
                                      (r"target\_identity", r"macro\_f1", "overall")]), small=True)
# Fine-tuned Bert per subtask: every combination (context; B: steps; C: propagation), ranked by the mean
head = f"{len(SECTIONS) + 2}. Fine-tuned Bert: every combination, ranked"
for t, key in [("a", "context"), ("b", "twostep-context"), ("c", "context")]:
    data = {lang: macro(tables / f"{t}-{key}_{lang}.tex") for lang in LANGS}
    add(head, ranked(SUBTASKS[t], data, BASE[t]), small=True)
# One step vs two steps (subtask B): each two-step model under its one-step counterpart
head = f"{len(SECTIONS) + 3}. One step vs two steps (subtask B)"
pairs = ["bert-zeroshot", r"two\_step\_bert-zeroshot", "llama-lm-zeroshot", r"two\_step\_llama-zeroshot",
         "qwen-lm-zeroshot-ours", r"two\_step\_qwen-zeroshot-ours"]
data = {lang: macro(tables / f"b-finetuned_{lang}.tex") for lang in LANGS}
add(head, table(SUBTASKS["b"], LANGS, {lang: {r: d[r] for r in pairs} for lang, d in data.items()}, BASE["b"], rules=(2, 4)))
fa = macro(tables / "b_FA.tex")
add(head, table("Subtask B (hate speech), Farsi (FA) development set", ["FA"], {"FA": {r: fa[r] for r in pairs[2:]}}, BASE["b"], rules=(2,)))
for t in "abc":
    add(f"{len(SECTIONS) + 4}. Farsi (FA) development set: zero-shot (all rows scored)",
        table(SUBTASKS[t], ["FA"], {"FA": one_step(macro(tables / f"{t}_FA.tex"))}, BASE[t]))

doc = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=1.8cm]{geometry}
\usepackage{booktabs}
\usepackage{xcolor}
\pagestyle{empty}
\begin{document}
\noindent\textbf{\Large Macro-F1 of all comparisons (default settings, single run each)}\\[4pt]
Our scores are on our held-out test split. Bold: best of our runs per column. Subtask C: Target--Identity
Macro-F1 (0.5 $\cdot$ target-type macro-F1 + 0.5 $\cdot$ identity macro-F1, as in \texttt{task\_c\_evaluation.py}).
A retrained model can differ by up to about 0.03 (two separately trained \texttt{chain\_bert} runs with the same training differed by up to 0.029 in their target-type score), so smaller differences are not meaningful with one run.
Model design (5): \texttt{lp\_bert} (label powerset) treats each combination of target type and identities seen in training as one class and predicts the most likely one, so it has no identity threshold (the others tune it on dev). Multi-label vs multi-class (7): the multi-label models (\texttt{mt\_bert}, \texttt{chain\_bert}) decide each label separately, \texttt{lp\_bert} picks one whole combination; target-type, identity and overall (Target--Identity) macro-F1.
Context injection (3, 4): a row per method, video title and description side by side; with decoders, append, embed and enhance use the LM head as \texttt{llama-lm}, concat the cls head (below a line: no cls-head row without context); the context is not truncated.
One step vs two steps with context (6): each context option once, both variants side by side.
Ranked (8): every fine-tuned Bert combination (A: context; B: context and steps; C: context, \texttt{chain\_bert}), best mean over EN, IT, NL first; grey rows are more than 0.03 below the best mean; \emph{plain}: fine-tuned Bert without context.
One step vs two steps (9): each two-step model below its one-step counterpart. \texttt{-zeroshot} for encoders (\texttt{bert}, \texttt{two\_step\_bert}, \texttt{chain\_bert}): encoder frozen, only the new head trained (untuned). \texttt{-ours}: our own Qwen2.5-7B-Instruct runs.\\[4pt]
$^\dagger$ Competition baseline from the organisers' repository
(\texttt{github.com/StereoQueerEval/StereoQueerEval\_SemEval-2027}). It is scored on the organisers'
evaluation data, not on our test split; for FA on the FA test set, not on the development set.

\section*{Default settings}
\small
\begin{tabular}{lll}
\toprule
Setting & Encoders (BERT-base, full fine-tuning) & Decoders (Llama 3.1 8B, Qwen2.5 7B Instruct; QLoRA) \\
\midrule
Learning rate & 2e-5 (Mosbach et al., 2021) & 2e-4 (QLoRA; Unsloth) \\
Batch size & 16 (Devlin et al., 2019) & 8 (Unsloth) \\
Epochs & 20 (Mosbach et al., 2021) & 2 (Unsloth: 1--3) \\
Warmup, schedule & 10\% linear warmup, linear decay & 3\% linear warmup (QLoRA), linear decay \\
Weight decay & 0.01 (Mosbach et al., 2021) & 0.01 (Unsloth) \\
Optimizer & AdamW with bias correction, clipping 1.0 & AdamW \\
Dropout & 0.1 (checkpoint) & LoRA dropout 0.05 (QLoRA) \\
LoRA & -- & $r$ 16, $\alpha$ 16, all linear layers (QLoRA; Unsloth) \\
Max.\ length & 256 tokens & 1024 tokens of text (+ prompt) \\
Chain weights & \texttt{head\_lr} 1e-3 (\texttt{chain\_bert}) & -- \\
\midrule
Threshold (A, C) & \multicolumn{2}{l}{best dev macro-F1 (0.05--0.95); dev = 20\% of the training split; B: argmax} \\
Split, seed & \multicolumn{2}{l}{80/20 train/test, grouped by context, split seed 42; run seed 0, one run each} \\
Few-shot & \multicolumn{2}{l}{1, 2, 4 examples per class (A, B), per target type (\texttt{gen\_llama}), per answer and question (\texttt{br\_*})} \\
\bottomrule
\end{tabular}
\normalsize

""" + "\n".join(parts) + r"\end{document}" + "\n"
out.mkdir(parents=True, exist_ok=True)
name = "macro_f1_pages" if PAGES else "macro_f1"
(out / f"{name}.tex").write_text(doc)
subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=out, check=True, capture_output=True)
print(out / f"{name}.pdf")
