"""Per-label precision, recall and F1 of every model, one PDF per model:
<out>/<subtask>/<comparison>/<model>.pdf, languages side by side. From the repo root (pdflatex):
    python scripts/label_pdfs.py outputs/tables/tex outputs/tables
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

tables, out = Path(sys.argv[1]), Path(sys.argv[2])
SUBTASKS = {"a": ("A_stereotype", "Subtask A (stereotype)"), "b": ("B_hate_speech", "Subtask B (hate speech)"),
            "c": ("C_target", "Subtask C (target)")}
COMPARISONS = {"finetuned": "zero-shot_vs_fine-tuned", "fewshot": "zero-shot_vs_few-shot",
               "context": "context_injection", "context-llama": "context_injection",
               "context-gen_llama": "context_injection", "models": "model_design",
               "twostep-context": "two_steps_with_context", "soft-context": "soft_propagation",
               "powerset": "model_design"}  # lp_bert next to the other C designs
PARTS = {"stereotype": "Stereotype", "hate\\_speech": "Hate speech", "target": "Target type", "identity": "Identities"}
METRICS = ["precision", "recall", "f1"]


def name(label):
    """Label as in macro_f1.pdf: -finetuned for trained runs, -ours for our Qwen runs."""
    label += "" if "zeroshot" in label or "frozen" in label else "-finetuned"
    label = re.sub(r"(-\d+shot)-zeroshot", r"\1", label)  # few-shot runs: not zero-shot
    label = label.replace("-frozen", "-zeroshot")  # untuned encoders: no fine-tuning
    return label + ("-ours" if "qwen" in label else "")


def per_class(path):
    """{model: {part: {class: {metric: value}}}} from the file's per-class tables."""
    res = {}
    for t in path.read_text().split(r"\end{table}"):
        m = re.search(r"\. (\S+), (precision|recall|f1) per class\.\}", t)
        if not m:
            continue
        part, metric = m[1].replace("_", r"\_"), m[2]
        lines = [l.strip() for l in t.splitlines()]
        classes = [c.strip() for c in next(l for l in lines if l.startswith("Model &")).rstrip("\\ ").split("&")[2:]]
        for l in lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]:
            cells = [re.sub(r"\{\\scriptsize.*?\}", "", c).strip() for c in l.rstrip("\\ ").split("&")]
            d = res.setdefault(name(cells[0]), {}).setdefault(part, {})
            for c, v in zip(classes, cells[2:]):
                d.setdefault(c, {})[metric] = float(v)
    return res


def document(model, header, data, scored_on="our held-out test split"):
    """data: {lang: {part: {class: {metric: value}}}}"""
    langs = list(data)
    s = [r"\documentclass[10pt]{article}", r"\usepackage[a4paper,landscape,margin=1.5cm]{geometry}",
         r"\usepackage{booktabs}", r"\usepackage{xcolor}", r"\pagestyle{empty}", r"\begin{document}",
         r"\noindent\textbf{\Large " + model + r"}\\[2pt]", header + r"\\[2pt]",
         r"Per-label precision (P), recall (R) and F1 on " + scored_on + "; single run.", ""]
    for part, part_name in PARTS.items():
        if part not in data[langs[0]]:
            continue
        classes = list(data[langs[0]][part])
        s += [r"\section*{" + part_name + "}", r"\begin{tabular}{l" + "ccc" * len(langs) + "}", r"\toprule",
              " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{l}}}" for l in langs) + r" \\",
              "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(langs))),
              "Label & " + " & ".join([r"\textcolor{gray}{P}", r"\textcolor{gray}{R}", r"\textbf{F1}"] * len(langs)) + r" \\", r"\midrule"]
        for c in classes:
            s.append(c + " & " + " & ".join((r"\textbf{%.3f}" if m == "f1" else r"\textcolor{gray}{%.3f}") % data[l][part][c][m] for l in langs for m in METRICS) + r" \\")
        s += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(s + [r"\end{document}", ""])


jobs = []  # (pdf path, latex source)
for t, (sub_dir, sub_name) in SUBTASKS.items():
    for key, comp_dir in COMPARISONS.items():
        files = sorted(tables.glob(f"{t}-{key}_*.tex"))
        if not files:
            continue
        data = {f.stem.split("_")[-1]: per_class(f) for f in files}
        data = {l: data[l] for l in ["EN", "IT", "NL"]}
        for model in data["EN"]:
            if key == "powerset" and "soft" in model:  # soft propagation only in its own folder
                continue
            header = f"{sub_name} --- {comp_dir.replace('_', ' ')}"
            jobs.append((out / sub_dir / comp_dir / f"{model.replace(chr(92), '')}.pdf",
                         document(model, header, {l: data[l][model] for l in data})))
for t in "abc":
    sub_dir, sub_name = SUBTASKS[t]
    for model, d in per_class(tables / f"{t}_FA.tex").items():
        jobs.append((out / sub_dir / "farsi_development" / f"{model.replace(chr(92), '')}.pdf",
                     document(model, f"{sub_name} --- Farsi (FA) development set, no training", {"FA": d}, "the FA development set")))

with tempfile.TemporaryDirectory() as tmp:
    for pdf, src in jobs:
        (Path(tmp) / "t.tex").write_text(src)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=tmp, check=True, capture_output=True)
        pdf.parent.mkdir(parents=True, exist_ok=True)
        (Path(tmp) / "t.pdf").replace(pdf)
print(len(jobs), "PDFs in", out)
