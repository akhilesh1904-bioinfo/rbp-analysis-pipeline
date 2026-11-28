"""HTML report helpers: warnings and the JASPAR export."""
import numpy as np

from rbp_pipeline.html_report import collect_warnings
from rbp_pipeline.motifs import write_jaspar


def _results(**kw):
    base = {"metrics": {"gc_baseline": {"roc_auc": 0.52}, "dinuc_baseline": {"roc_auc": 0.6}},
            "comparisons": {"cnn_vs_gc_baseline": {"diff": 0.3, "ci_low": 0.25, "ci_high": 0.35}},
            "n_test": 1000, "bootstrap": {"n_units": 400}}
    base.update(kw)
    return base


def test_no_warnings_for_a_clean_run():
    assert collect_warnings(_results()) == []


def test_warnings_flag_composition_qc_and_small_tests():
    r = _results(n_test=120, matching={"fraction_unmatched": 0.2},
                 leakage={"mode": "report", "test": {"fraction_flagged": 0.1}},
                 expression={"positives_in_expressed_genes": 0.5},
                 negatives_qc={"warnings": ["30% of negatives lie antisense"]},
                 seed_summary={"cnn": {"roc_auc": {"sd": 0.05}}})
    r["metrics"]["gc_baseline"]["roc_auc"] = 0.75
    r["metrics"]["dinuc_baseline"]["roc_auc"] = 0.8
    r["comparisons"]["cnn_vs_dinuc_baseline"] = {"diff": 0.01, "ci_low": -0.02, "ci_high": 0.04}
    text = " ".join(collect_warnings(r))
    for fragment in ("GC content alone", "Dinucleotide composition alone", "does not significantly beat the "
                     "dinucleotide", "antisense", "no matched negative", "resemble training", "expressed",
                     "Small test set", "varies across seeds"):
        assert fragment in text, fragment


def test_jaspar_export(tmp_path):
    pwm = np.array([[1, 0, 0, 0], [0, 0.5, 0.5, 0]])
    path = write_jaspar([{"id": "m1", "alt": "AS", "pwm": pwm, "n_sites": 10}], tmp_path / "m.jaspar")
    lines = path.read_text().splitlines()
    assert lines[0] == ">m1\tAS"
    assert lines[1].split() == ["A", "[", "10", "0", "]"] and lines[2].split() == ["C", "[", "0", "5", "]"]
    assert lines[4].startswith("T [")
