"""Execute M4 from a fresh kernel using the active Python environment."""

from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    path = root / 'notebooks/04_advanced_models.ipynb'
    notebook = nbformat.read(path, as_version=4)
    manager = KernelManager(kernel_name='python3')
    manager.kernel_spec.argv[0] = sys.executable
    client = NotebookClient(notebook, km=manager, timeout=1800, startup_timeout=60,
                            resources={'metadata': {'path': str(root)}},
                            on_cell_start=lambda cell, cell_index: print(
                                f'Cell {cell_index + 1}/{len(notebook.cells)}', flush=True))
    print('Starting notebook kernel:', sys.executable, flush=True)
    try:
        client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    nbformat.write(notebook, path)
    print('Executed notebooks/04_advanced_models.ipynb without cell errors.')
