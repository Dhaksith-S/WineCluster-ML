from pathlib import Path

import nbformat


def test_notebook_contains_a_complete_executed_workflow():
    root = Path(__file__).resolve().parents[1]
    notebook = nbformat.read(root / "notebooks" / "wine_clustering.ipynb", as_version=4)
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert len(cells) >= 8
    assert [cell.execution_count for cell in cells] == list(range(1, len(cells) + 1))
    assert not any(output.output_type == "error" for cell in cells for output in cell.outputs)
    images = [
        output for cell in cells for output in cell.outputs
        if output.output_type == "display_data" and "image/png" in output.data
    ]
    assert len(images) >= 4
