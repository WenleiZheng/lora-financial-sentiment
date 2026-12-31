"""The committed results must be internally consistent and match what the README reports."""
import json

import numpy as np
import pytest

from common import LABELS, RESULTS, ROOT, ROWS

FILES = sorted(p for p in RESULTS.glob("*.json"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_result_file_is_self_consistent(path):
    r = json.loads(path.read_text())
    cm = np.array(r["confusion_matrix"])
    assert cm.shape == (3, 3) and cm.sum() == r["n"]
    assert abs(np.trace(cm) / cm.sum() - r["accuracy"]) < 1e-3
    f1 = []
    for k in range(3):
        tp, fp, fn = cm[k, k], cm[:, k].sum() - cm[k, k], cm[k, :].sum() - cm[k, k]
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    assert np.allclose(f1, [r["per_class_f1"][n] for n in LABELS], atol=2e-4)
    assert abs(np.mean(f1) - r["macro_f1"]) < 2e-4


def test_all_runs_use_the_same_evaluation_sample():
    sizes = {json.loads(p.read_text())["n"] for p in FILES}
    assert sizes == {1000}


def expected_rows():
    """The table as the JSON result files say it should read."""
    assert {p.stem for p in FILES} == {name for name, _ in ROWS}, "every result file needs a row, and every row a file"
    out = []
    for name, label in ROWS:
        r = json.loads((RESULTS / f"{name}.json").read_text())
        values = [r["accuracy"], r["macro_f1"], *(r["per_class_f1"][n] for n in LABELS)]
        out.append("| " + " | ".join([label, *(f"{v:.3f}" for v in values)]) + " |")
    return out


def table_rows(path):
    """Data rows of the table with a Macro-F1 column, without bold marks."""
    lines = path.read_text().replace("**", "").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| Model |") and "Macro-F1" in line)
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append(line)
    return rows


@pytest.mark.parametrize("path", [ROOT / "README.md", RESULTS / "results_table.md"], ids=lambda p: p.name)
def test_table_matches_the_json_results(path):
    assert table_rows(path) == expected_rows()
