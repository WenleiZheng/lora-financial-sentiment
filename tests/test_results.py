"""The committed results must be internally consistent and match what the README reports."""
import json

import numpy as np
import pytest

from common import LABELS, RESULTS, ROOT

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


def test_readme_table_matches_results_table():
    """Every row of results_table.md has a README row with the same five numbers (labels may be worded differently)."""
    def numbers(row):
        return tuple(c.strip() for c in row.strip("|").split("|")[1:])

    table = (ROOT / "results" / "results_table.md").read_text().strip().splitlines()[2:]
    readme_rows = {numbers(r) for r in (ROOT / "README.md").read_text().replace("**", "").splitlines() if r.startswith("|")}
    for row in table:
        assert numbers(row) in readme_rows, f"README is out of date for: {row}"
