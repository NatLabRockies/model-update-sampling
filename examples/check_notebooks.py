"""Execute example notebooks without writing outputs into the source files."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

for path in sorted(Path(__file__).resolve().parent.glob("*.ipynb")):
    print(f"Checking {path.name}", flush=True)
    client = NotebookClient(
        nbformat.read(path, as_version=4),
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
