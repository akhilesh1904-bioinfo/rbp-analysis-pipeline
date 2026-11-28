"""The synthetic demo dataset, and compare across runs and an evaluation."""
import os

import pandas as pd
import pytest
import yaml

from conftest import needs_tools
from rbp_pipeline.cli import main
from rbp_pipeline.config import load_config
from rbp_pipeline.demo import CHROMS, DATASETS, make_demo


def test_demo_files_are_consistent(tmp_path):
    paths = make_demo(tmp_path / "demo")
    d = tmp_path / "demo"
    for name, *_ in DATASETS:
        cfg = load_config(d / "configs" / f"{name}.yaml")
        assert cfg.name == name and os.path.isfile(cfg.input) and os.path.isfile(cfg.reference.genome)
        peaks = pd.read_csv(cfg.input, sep="\t", header=None)
        assert set(peaks[0]) <= set(CHROMS) and (peaks[6] >= 3).all() and (peaks[2] > peaks[1]).all()
        genes = peaks[3].str.rsplit("_", n=1).str[0]
        assert not genes.str.endswith("_4").any()               # no peaks in the "unexpressed" genes
    assert pd.read_csv(paths["runs"])["config"].tolist() == ["configs/RBP_A_CELL1.yaml", "configs/RBP_B_CELL1.yaml"]
    ev = pd.read_csv(paths["evaluate"])
    assert ev.to_dict(orient="records") == [{"config": "configs/RBP_A_CELL2.yaml", "model": "RBP_A_CELL1"}]
    # the two proteins' planted sites never overlap
    a = pd.read_csv(d / "RBP_A_CELL1_peaks.bed", sep="\t", header=None)
    b = pd.read_csv(d / "RBP_B_CELL1_peaks.bed", sep="\t", header=None)
    m = a.merge(b, on=0)
    assert not ((m["1_x"] < m["2_y"]) & (m["1_y"] < m["2_x"])).any()


@needs_tools
def test_demo_runs_evaluate_and_compare(tmp_path, monkeypatch):
    make_demo(tmp_path / "demo")
    monkeypatch.chdir(tmp_path / "demo")
    monkeypatch.setenv("RBP_PIPELINE_CACHE", str(tmp_path / "shared_cache"))
    quick = ["--set", "model.epochs=4", "--set", "steps.interpretation=false", "--set", "evaluation.bootstrap=50"]
    assert main(["run", "configs/RBP_A_CELL1.yaml"] + quick) == 0
    assert main(["run", "configs/RBP_B_CELL1.yaml"] + quick) == 0
    assert main(["evaluate", "configs/RBP_A_CELL2.yaml", "--model", "results/RBP_A_CELL1"] + quick) == 0
    assert (tmp_path / "shared_cache").is_dir() and not (tmp_path / "demo" / "results" / "_cache").exists()

    runs = ["results/RBP_A_CELL1", "results/RBP_B_CELL1", "results/RBP_A_CELL2"]
    assert main(["compare"] + runs + ["--out", "results/compare"]) == 0
    out = tmp_path / "demo" / "results" / "compare"
    table = pd.read_csv(out / "compare_metrics.csv")
    assert table["name"].tolist() == ["RBP_A_CELL1", "RBP_B_CELL1", "RBP_A_CELL2"]
    assert table["kind"].tolist() == ["run", "run", "evaluate"]
    assert table.loc[2, "models_from"] == "RBP_A_CELL1"
    assert (table["cnn_roc_auc"] > 0.8).all() and (table["gc_baseline_roc_auc"].between(0.35, 0.65)).all()
    assert table.loc[0, "peaks_UTR"] + table.loc[0, "peaks_exonic"] > 0.7
    for f in ("compare_report.html", "compare_auc.png", "compare_roc_pr.png", "compare_regions.png"):
        assert (out / f).exists(), f
    html = (out / "compare_report.html").read_text()
    assert "evaluate of RBP_A_CELL1" in html and html.count("data:image/png;base64,") == 3

    assert main(["compare", "results/RBP_A_CELL1", "results/RBP_A_CELL1", "--out", "x"]) == 1   # duplicate names
    assert main(["compare", str(tmp_path), "--out", "x"]) == 1                                   # not a run folder
