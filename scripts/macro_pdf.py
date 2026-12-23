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
    ("Soft propagation with context (chain\\_bert)", "soft-context", "c"),
]
# Qwen2.5-7B-Instruct (zero-shot), github.com/StereoQueerEval/StereoQueerEval_SemEval-2027 README
BASELINE = r"Qwen2.5-7B-Instruct (zero-shot)$^\dagger$"
BASE = {
    "a": {"EN": 0.6833, "IT": 0.6353, "NL": 0.6254, "FA": 0.5584},
    "b": {"EN": 0.4418, "IT": 0.5033, "NL": 0.4515, "FA": 0.4219},
    "c": {"EN": 0.4479, "IT": 0.4531, "NL": 0.4403, "FA": 0.3446},
}
DEC = {"a": "context-llama", "b": "context-llama", "c": "context-gen_llama"}  # tables of "context-dec"
PAIRS = ("twostep-context", "soft-context")  # tables of pairs: one vs two steps, hard vs soft
CLS = "llama-finetuned"  # cls-head baseline of concat (decoder context tables)
OURS = "-ours"  # suffix for our own Qwen runs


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


PAGES = "--pages" in sys.argv  # every comparison section starts on a new page
parts, heads = [], []


def add(head, tab):
    """One results table, under its section's heading (on a new page with PAGES)."""
    if head not in heads:
        heads.append(head)
        parts.append(("\\clearpage\n" if PAGES else "") + "\\section*{" + head + "}")
    parts.append("{\\footnotesize\n" + tab + "}" if PAGES and "Context" in head else tab)  # 6 tables: one page


for i, (name, key, subtasks) in enumerate(SECTIONS, 1):
    head = f"{i}. {name}"
    for t in subtasks:
        data = {lang: macro(tables / f"{t}-{DEC[t] if key == 'context-dec' else key}_{lang}.tex") for lang in LANGS}
        data = data if key == "twostep-context" else {lang: one_step(d) for lang, d in data.items()}
        if key in PAIRS:  # each variant below its counterpart: no context, then per method
            for ctx, ctx_name in [("yt_title", "video title"), ("yt_description", "video description")]:
                keep = {lang: {r: v for r, v in d.items() if "yt" not in r or r.endswith(ctx.replace("_", r"\_") + "-finetuned")}
                        for lang, d in data.items()}
                add(head, table(f"{SUBTASKS[t]}, {ctx_name}", LANGS, keep, BASE[t], rules=(2, 4, 6, 8)))
            continue
        if not key.startswith("context"):
            add(head, table(SUBTASKS[t], LANGS, data, BASE[t]))
            continue
        for ctx, ctx_name in [("yt_title", "video title"), ("yt_description", "video description")]:
            keep = {lang: {r: v for n, (r, v) in enumerate(d.items()) if n == 0 or r == CLS or r.endswith(ctx.replace("_", r"\_") + "-finetuned")}
                    for lang, d in data.items()}
            rules = tuple(n for n, r in enumerate(keep["EN"]) if r == CLS)  # concat below its own baseline
            add(head, table(f"{SUBTASKS[t]}, {ctx_name}", LANGS, keep, BASE[t], split=True, rules=rules))
# Best fine-tuned Bert per subtask: every combination (context; B: steps; C: propagation), ranked by the mean
head = f"{len(SECTIONS) + 1}. Fine-tuned Bert: every combination, ranked"
for t, key in [("a", "context"), ("b", "twostep-context"), ("c", "soft-context")]:
    data = {lang: macro(tables / f"{t}-{key}_{lang}.tex") for lang in LANGS}
    mean = {r: sum(data[lang][r] for lang in LANGS) / len(LANGS) for r in data["EN"]}
    rank = sorted(mean, key=mean.get, reverse=True)
    data = {lang: {r: data[lang][r] for r in rank} for lang in LANGS} | {"mean": {r: mean[r] for r in rank}}
    base = BASE[t] | {"mean": sum(BASE[t][lang] for lang in LANGS) / len(LANGS)}
    add(head, table(f"{SUBTASKS[t]}, ranked by the mean over EN, IT, NL", LANGS + ["mean"], data, base))
# One step vs two steps (subtask B): each two-step model under its one-step counterpart
head = f"{len(SECTIONS) + 2}. One step vs two steps (subtask B)"
pairs = ["bert-zeroshot", r"two\_step\_bert-zeroshot", "llama-lm-zeroshot", r"two\_step\_llama-zeroshot",
         "qwen-lm-zeroshot-ours", r"two\_step\_qwen-zeroshot-ours"]
data = {lang: macro(tables / f"b-finetuned_{lang}.tex") for lang in LANGS}
add(head, table(SUBTASKS["b"], LANGS, {lang: {r: d[r] for r in pairs} for lang, d in data.items()}, BASE["b"], rules=(2, 4)))
fa = macro(tables / "b_FA.tex")
add(head, table("Subtask B (hate speech), Farsi (FA) development set", ["FA"], {"FA": {r: fa[r] for r in pairs[2:]}}, BASE["b"], rules=(2,)))
for t in "abc":
    add(f"{len(SECTIONS) + 3}. Farsi (FA) development set: zero-shot (all rows scored)",
        table(SUBTASKS[t], ["FA"], {"FA": one_step(macro(tables / f"{t}_FA.tex"))}, BASE[t]))

doc = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=1.8cm]{geometry}
\usepackage{booktabs}
\pagestyle{empty}
\begin{document}
\noindent\textbf{\Large Macro-F1 of all comparisons (default settings, single run each)}\\[4pt]
Our scores are on our held-out test split. Bold: best of our runs per column. Subtask C: Target--Identity
Macro-F1 (0.5 $\cdot$ target-type macro-F1 + 0.5 $\cdot$ identity macro-F1, as in \texttt{task\_c\_evaluation.py}).
Context injection: the first row is the model without context. Context injection with decoders: \texttt{ctx\_llama} (A, B) and \texttt{ctx\_gen\_llama} (C), QLoRA; append, embed and enhance (LM head) against \texttt{llama-lm}, concat (cls head) against \texttt{llama} below the second line; the context is not truncated. Fine-tuned Bert, ranked: every combination of a subtask (A: context; B: context and steps; C: context and propagation), best mean first; one run each, and a retrained model can differ by about $\pm$0.02--0.03, so neighbouring rows are often not really different. One step vs two steps: each two-step model below its one-step counterpart. Two steps with context, soft propagation: each two-step (soft) run directly below its one-step (hard) counterpart, without context first; the soft runs are separately trained models (training is the same as hard, only prediction differs). \texttt{-zeroshot} for encoders (\texttt{bert}, \texttt{two\_step\_bert}, \texttt{chain\_bert}): encoder frozen, only the new head trained (untuned). \texttt{-ours}: our own Qwen2.5-7B-Instruct runs.\\[4pt]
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
