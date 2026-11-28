from __future__ import annotations

import traceback
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

NOTEBOOK = Path("notebooks/EDA.ipynb")
nb = nbf.read(NOTEBOOK, as_version=4)

# Execute setup cell + rich-feature section only.
targets: list[int] = []
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    if "PROJECT_ROOT = Path.cwd()" in cell.source:
        targets.append(i)
    if "Расширенный feature store" in (nb.cells[i - 1].source if i else ""):
        # mark start; collect following code until augmentation
        pass

start = None
end = None
for i, cell in enumerate(nb.cells):
    if cell.cell_type == "markdown" and "Расширенный feature store" in cell.source:
        start = i
    if start is not None and cell.cell_type == "markdown" and "Аугментации данных" in cell.source:
        end = i
        break
if start is None or end is None:
    raise SystemExit(f"section bounds not found start={start} end={end}")

setup_idx = next(
    i
    for i, cell in enumerate(nb.cells)
    if cell.cell_type == "code" and "PROJECT_ROOT = Path.cwd()" in cell.source
)
run_indices = [setup_idx] + [
    i for i in range(start, end) if nb.cells[i].cell_type == "code"
]
print("Executing cells:", run_indices)

# Build a temporary notebook with only needed cells, execute, copy outputs back.
tmp = nbf.v4.new_notebook()
tmp.metadata = nb.metadata
tmp.cells = [nb.cells[i] for i in run_indices]
client = NotebookClient(
    tmp,
    timeout=600,
    kernel_name="python3",
    resources={"metadata": {"path": str(Path.cwd())}},
)
try:
    client.execute()
except Exception:
    traceback.print_exc()
    # Still copy whatever outputs were produced.
    pass

for src_i, dst_i in enumerate(run_indices):
    nb.cells[dst_i].outputs = tmp.cells[src_i].get("outputs", [])
    nb.cells[dst_i].execution_count = tmp.cells[src_i].get("execution_count")
    # Surface errors clearly
    for out in nb.cells[dst_i].outputs:
        if out.get("output_type") == "error":
            print("ERROR in cell", dst_i, out.get("ename"), out.get("evalue"))

nbf.write(nb, NOTEBOOK)
print(f"Updated outputs in {NOTEBOOK}")
