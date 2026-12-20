"""Execute a notebook's code cells in-process (no jupyter needed)."""
import json
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")


def run_notebook(path: Path) -> None:
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    g = {"__name__": "__main__"}
    print(f"\n===== RUN {path.name} =====")
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", [])).strip()
        if not src:
            continue
        print(f"\n--- cell {i} ---")
        try:
            exec(compile(src, f"{path.name}:{i}", "exec"), g)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
    print(f"\n===== DONE {path.name} =====")


if __name__ == "__main__":
    run_notebook(Path(sys.argv[1]))
