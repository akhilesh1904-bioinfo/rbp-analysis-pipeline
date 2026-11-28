"""
Compare several runs (one per protein / cell line) and evaluations side by side:
a metrics table with CIs, overlaid ROC and PR curves, model-vs-baseline AUCs, region breakdowns of
the peaks, and the top learned features of each run. Writes compare_metrics.csv, figures and a
self-contained compare_report.html.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from . import PipelineError, __version__
from .html_report import CSS, MODEL_LABELS, _e, _img, _table

log = logging.getLogger("rbp_pipeline")

REGIONS = ["UTR", "exonic", "intronic", "intergenic"]
MODELS = ("cnn", "lr", "ensemble", "gc_baseline", "dinuc_baseline")


def load_run(run_dir: Path) -> Dict[str, Any]:
    """Read what compare needs from one run or evaluation folder."""
    run_dir = Path(run_dir).expanduser()
    metrics_files = sorted(run_dir.glob("*_metrics.json"))
    if not metrics_files:
        raise PipelineError(f"No *_metrics.json in {run_dir}: is this a results folder of rbp-pipeline run/evaluate?")
    mfile = metrics_files[0]
    name = mfile.name[: -len("_metrics.json")]
    metrics = json.loads(mfile.read_text())
    run = {"name": name, "dir": run_dir, "metrics": metrics, "kind": "evaluate" if metrics.get("models") else "run"}
    scores = run_dir / f"{name}_test_scores.csv"
    run["scores"] = pd.read_csv(scores) if scores.exists() else None
    preds = run_dir / f"{name}_predictions.csv"
    run["predictions"] = pd.read_csv(preds, usecols=lambda c: c in ("region_type", "split")) if preds.exists() else None
    interp = run_dir / "interpretation" / "interpretation_summary.json"
    run["interpretation"] = json.loads(interp.read_text()) if interp.exists() else None
    return run


def _row(run: Dict[str, Any]) -> Dict[str, Any]:
    m = run["metrics"]
    mm = m.get("metrics", {})
    row: Dict[str, Any] = {"name": run["name"], "kind": run["kind"], "n_test": m.get("n_test"),
                           "bootstrap_unit": (m.get("bootstrap") or {}).get("unit")}
    if run["kind"] == "evaluate":
        row["models_from"] = (m.get("models") or {}).get("name")
    for k in MODELS:
        if k in mm:
            row[f"{k}_roc_auc"] = mm[k]["roc_auc"]
            ci = mm[k].get("roc_auc_ci") or [None, None]
            row[f"{k}_roc_auc_ci_low"], row[f"{k}_roc_auc_ci_high"] = ci
            row[f"{k}_pr_auc"] = mm[k]["pr_auc"]
    for key, d in (m.get("comparisons") or {}).items():
        row[f"{key}_diff"], row[f"{key}_ci_low"], row[f"{key}_ci_high"] = d["diff"], d["ci_low"], d["ci_high"]
    row["gc_positive"], row["gc_negative"] = m.get("gc_positive"), m.get("gc_negative")
    row["fraction_unmatched"] = (m.get("matching") or {}).get("fraction_unmatched")
    row["test_leakage_fraction"] = ((m.get("leakage") or {}).get("test") or {}).get("fraction_flagged")
    row.update({f"peaks_{r}": v for r, v in _regions(run).items()})
    it = run["interpretation"] or {}
    row["top_cnn_kmers"] = " ".join((it.get("cnn") or {}).get("top_kmers", [])[:5])
    st = it.get("streme") or {}
    row["top_streme_motifs"] = " ".join(r["consensus"] for r in (st.get("motifs") or [])[:3])
    tt = it.get("tomtom") or {}
    row["top_tomtom_matches"] = "; ".join(f"{r.get('query_consensus')}→{r.get('target_name') or r.get('target')}"
                                          for r in (tt.get("matches") or [])[:3])
    return row


def _regions(run: Dict[str, Any]) -> Dict[str, float]:
    p = run["predictions"]
    if p is None or "region_type" not in p:
        return {}
    vc = p["region_type"].value_counts(normalize=True)
    return {r: float(vc.get(r, 0.0)) for r in REGIONS}


def _plot_curves(runs: List[Dict[str, Any]], out: Path) -> Optional[Path]:
    have = [r for r in runs if r["scores"] is not None]
    if not have:
        return None
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for i, r in enumerate(have):
        s, c = r["scores"], colors[i % 10]
        y = s["label"].to_numpy()
        fpr, tpr, _ = roc_curve(y, s["cnn_prob"])
        auc = r["metrics"]["metrics"]["cnn"]["roc_auc"]
        axes[0].plot(fpr, tpr, color=c, lw=2, label=f"{r['name']} CNN ({auc:.3f})")
        if "dinuc_baseline" in s:
            fpr, tpr, _ = roc_curve(y, s["dinuc_baseline"])
            axes[0].plot(fpr, tpr, color=c, lw=1, ls=":", alpha=0.8)
        prec, rec, _ = precision_recall_curve(y, s["cnn_prob"])
        ap = r["metrics"]["metrics"]["cnn"]["pr_auc"]
        axes[1].plot(rec, prec, color=c, lw=2, label=f"{r['name']} CNN ({ap:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC, held-out test chromosomes (dotted: dinucleotide baseline)")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Precision-recall, held-out test chromosomes")
    for ax in axes:
        ax.grid(True, alpha=0.3); ax.legend(fontsize=9, loc="lower right" if ax is axes[0] else "lower left")
    plt.tight_layout()
    path = out / "compare_roc_pr.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


def _plot_aucs(table: pd.DataFrame, out: Path) -> Path:
    keys = [k for k in MODELS if f"{k}_roc_auc" in table]
    x = np.arange(len(table))
    w = 0.8 / max(len(keys), 1)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(table) + 2), 4.5))
    palette = {"cnn": "#2196F3", "lr": "#4CAF50", "ensemble": "#FF5722", "gc_baseline": "#9E9E9E",
               "dinuc_baseline": "#616161"}
    for j, k in enumerate(keys):
        v = table[f"{k}_roc_auc"].to_numpy(dtype=float)
        lo = table.get(f"{k}_roc_auc_ci_low", pd.Series([np.nan] * len(table))).to_numpy(dtype=float)
        hi = table.get(f"{k}_roc_auc_ci_high", pd.Series([np.nan] * len(table))).to_numpy(dtype=float)
        err = np.vstack([np.nan_to_num(v - lo), np.nan_to_num(hi - v)])
        ax.bar(x + (j - (len(keys) - 1) / 2) * w, v, w, yerr=err, capsize=2, color=palette[k],
               label=MODEL_LABELS[k], hatch="//" if "baseline" in k else None, edgecolor="white")
    ax.axhline(0.5, color="k", lw=1, ls="--", alpha=0.5)
    ax.set_xticks(x, table["name"], rotation=20, ha="right")
    ax.set_ylim(0.3, 1.02); ax.set_ylabel("ROC-AUC (95% CI)")
    ax.set_title("Models vs composition baselines")
    ax.legend(fontsize=9, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    path = out / "compare_auc.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


def _plot_regions(table: pd.DataFrame, out: Path) -> Optional[Path]:
    cols = [f"peaks_{r}" for r in REGIONS if f"peaks_{r}" in table]
    t = table.dropna(subset=cols) if cols else table.iloc[0:0]
    if t.empty:
        return None
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(t) + 2), 4))
    bottom = np.zeros(len(t))
    colors = {"UTR": "#8E24AA", "exonic": "#1E88E5", "intronic": "#43A047", "intergenic": "#BDBDBD"}
    for r in REGIONS:
        if f"peaks_{r}" in t:
            v = t[f"peaks_{r}"].to_numpy(dtype=float) * 100
            ax.bar(t["name"], v, bottom=bottom, color=colors[r], label=r)
            bottom += v
    ax.set_ylabel("% of peaks"); ax.set_title("Where the peaks are")
    ax.legend(fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
    plt.xticks(rotation=20, ha="right"); plt.tight_layout()
    path = out / "compare_regions.png"
    plt.savefig(path, dpi=130); plt.close()
    return path


def _html(table: pd.DataFrame, runs: List[Dict[str, Any]], out: Path) -> Path:
    def auc(row, k):
        v = row.get(f"{k}_roc_auc")
        if v is None or pd.isna(v):
            return "—"
        lo, hi = row.get(f"{k}_roc_auc_ci_low"), row.get(f"{k}_roc_auc_ci_high")
        ci = f' <span class="ci">[{lo:.3f}–{hi:.3f}]</span>' if lo is not None and not pd.isna(lo) else ""
        return f"{v:.3f}{ci}"

    def diff(row, key):
        d = row.get(f"{key}_diff")
        if d is None or pd.isna(d):
            return "—"
        lo, hi = row[f"{key}_ci_low"], row[f"{key}_ci_high"]
        sig = lo > 0 or hi < 0
        return f'{d:+.3f} <span class="ci">[{lo:+.3f}, {hi:+.3f}]</span> ' + \
            ('<span class="yes">✓</span>' if sig else '<span class="no">n.s.</span>')

    recs = table.to_dict(orient="records")
    perf = _table(["Dataset", "Type", "Test seqs", "CNN", "k-mer LR", "GC only", "Dinucleotide", "CNN − GC",
                   "CNN − dinucleotide"],
                  [(_e(r["name"]), _e(r["kind"] + (f" of {r['models_from']}" if isinstance(r.get("models_from"), str) else "")),
                    f"{int(r['n_test']):,}" if r.get("n_test") else "—", auc(r, "cnn"), auc(r, "lr"),
                    auc(r, "gc_baseline"), auc(r, "dinuc_baseline"), diff(r, "cnn_vs_gc_baseline"),
                    diff(r, "cnn_vs_dinuc_baseline")) for r in recs], "num")
    feats = _table(["Dataset", "Top CNN k-mers", "STREME motifs", "Best known-motif matches"],
                   [(_e(r["name"]), _e(r.get("top_cnn_kmers") or "—"), _e(r.get("top_streme_motifs") or "—"),
                     _e(r.get("top_tomtom_matches") or "—")) for r in recs if r["kind"] == "run"])
    qc = _table(["Dataset", "GC peaks / negatives", "Unmatched peaks", "Test leakage"],
                [(_e(r["name"]),
                  f"{r['gc_positive']:.1f}% / {r['gc_negative']:.1f}%" if r.get("gc_positive") is not None else "—",
                  f"{100 * r['fraction_unmatched']:.1f}%" if r.get("fraction_unmatched") is not None
                  and not pd.isna(r["fraction_unmatched"]) else "—",
                  f"{100 * r['test_leakage_fraction']:.1f}%" if r.get("test_leakage_fraction") is not None
                  and not pd.isna(r["test_leakage_fraction"]) else "—") for r in recs], "num")
    links = "".join(f"<li>{_e(r['name'])}: <code>{_e(r['dir'])}</code></li>" for r in runs)
    doc = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>rbp-pipeline comparison</title>'
           f"<style>{CSS}</style></head><body><h1>Comparison of {len(runs)} datasets</h1>"
           f'<div class="meta">rbp-pipeline v{_e(__version__)}</div>'
           '<section><h2>Performance on held-out test chromosomes</h2>'
           "<p>ROC-AUC with 95% bootstrap CIs. The last two columns are paired differences between the CNN and "
           "each composition baseline (✓: CI excludes zero). Evaluations score models trained on another "
           "dataset; only chromosomes those models never saw are scored.</p>"
           + perf + _img(out / "compare_auc.png", "Models vs baselines") + _img(out / "compare_roc_pr.png",
                                                                                "ROC and PR curves") + "</section>"
           + '<section><h2>Data</h2>' + qc + _img(out / "compare_regions.png", "Region classes of the peaks")
           + "</section>"
           + '<section><h2>What each model learned</h2>' + feats + "</section>"
           + f"<section><h2>Inputs</h2><ul>{links}</ul><p>Full table: compare_metrics.csv. Per-dataset detail: "
           "each folder's HTML report.</p></section></body></html>")
    path = out / "compare_report.html"
    path.write_text(doc, encoding="utf-8")
    return path


def compare_runs(run_dirs: Sequence[Path], out: Path) -> Dict[str, Path]:
    """Compare runs/evaluations; returns the paths written."""
    out = Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    runs = [load_run(d) for d in run_dirs]
    names = [r["name"] for r in runs]
    if len(set(names)) != len(names):
        raise PipelineError(f"Duplicate run names: {names}; each dataset needs its own name")
    log.info(f"Comparing {len(runs)} datasets: {', '.join(names)}")
    table = pd.DataFrame([_row(r) for r in runs])
    table.to_csv(out / "compare_metrics.csv", index=False)
    paths = {"table": out / "compare_metrics.csv", "auc": _plot_aucs(table, out)}
    roc = _plot_curves(runs, out)
    reg = _plot_regions(table, out)
    paths.update({k: v for k, v in (("curves", roc), ("regions", reg)) if v})
    paths["html"] = _html(table, runs, out)
    for r in table.to_dict(orient="records"):
        log.info(f"  {r['name']:<24} CNN {r.get('cnn_roc_auc', float('nan')):.3f}   "
                 f"GC {r.get('gc_baseline_roc_auc', float('nan')):.3f}   "
                 f"dinucleotide {r.get('dinuc_baseline_roc_auc', float('nan')):.3f}")
    log.info(f"  Report: {paths['html']}")
    return paths
