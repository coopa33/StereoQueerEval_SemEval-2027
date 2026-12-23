"""Turn the comparison runs of notebooks/colab2.ipynb (sections 5-16 and 18-24) into task lists for Snellius,
or, with --tables, write their LaTeX tables once all runs are done (login node, CPU only).

The notebook stays the single source of truth: its cells are executed here with a stand-in for
get_ipython() that collects the shell commands instead of running them. Run from the repo root:
    python scripts/snellius_commands.py           # outputs/snellius/{enhance,main,ctx,fa,ctx_dec,two_step,soft,powerset,fa_enhance,fa_ctx}.txt, one command per line
    python scripts/snellius_commands.py --tables  # outputs/tables/*.tex (the notebook's tex() cells)
"""

import json
import re
import sys
from pathlib import Path


class Collect:
    def __init__(self):
        self.cmds = []

    def system(self, cmd):
        self.cmds.append(cmd)


def main() -> None:
    tables = "--tables" in sys.argv
    cells = json.loads(Path("notebooks/colab2.ipynb").read_text())["cells"]
    ip = Collect()
    env = {"get_ipython": lambda: ip, "display": print}
    lists = {"enhance": [], "main": [], "ctx": [], "fa": [], "ctx_dec": [], "two_step": [], "soft": [], "powerset": [], "fa_enhance": [], "fa_ctx": []}  # ctx, ctx_dec, two_step, soft wait for enhance, fa_ctx for fa_enhance (the `enhance` method reads its files)
    section = 0
    for cell in cells:
        src = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            if m := re.match(r"## (\d+)\.", src):
                section = int(m[1])
            continue
        if not (section == 1 or 5 <= section <= 16 or section >= 18) or src.startswith("results(") or (src.startswith("tex(") and not tables):
            continue
        # IPython `!cmd {x}` lines (section 5) -> get_ipython().system(f"cmd {x}")
        src = re.sub(r"^(\s*)!(.*)$", lambda m: f'{m[1]}get_ipython().system(f"{m[2]}")', src, flags=re.M)
        n = len(ip.cmds)
        exec(src, env)
        key = ("fa_enhance" if "enhance_context" in src else "fa_ctx") if section == 24 else "powerset" if section == 23 else "soft" if section == 22 else "two_step" if section == 21 else "ctx_dec" if section >= 18 else "enhance" if section == 5 else "ctx" if "ctx_pipeline(" in src else "fa" if section == 16 else "main"
        lists[key] += ip.cmds[n:]
    if tables:
        return
    out = Path("outputs/snellius")
    out.mkdir(parents=True, exist_ok=True)
    for key, cmds in lists.items():
        (out / f"{key}.txt").write_text("".join(c + "\n" for c in cmds))
        print(f"{out / key}.txt: {len(cmds)} runs")


if __name__ == "__main__":
    main()
