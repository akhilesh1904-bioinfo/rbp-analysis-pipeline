"""
Self-contained HTML report: one file with every figure embedded, readable offline and easy to share.

Sections: summary, warnings, data and negatives QC, performance, interpretation, top predictions,
methods, and the exact configuration and software versions.
"""
from __future__ import annotations

import base64
import html
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from . import __version__
from .config import Config
from .evaluation import interpret_auc
from .genome import gc_fraction

log = logging.getLogger("rbp_pipeline")

MODEL_LABELS = {"cnn": "CNN", "lr": "k-mer LR", "ensemble": "Ensemble", "gc_baseline": "GC only",
                "dinuc_baseline": "Dinucleotide composition"}
PERFORMANCE_FIGURES = [("roc_curve", "ROC curves"), ("pr_curve", "Precision-recall curves"),
                       ("calibration", "Calibration"), ("confusion_matrices", "Confusion matrices"),
                       ("score_distributions", "Score distributions"), ("cnn_training_curve", "CNN training curve")]
INTERP_FIGURES = [("interp_position_importance", "Importance around the peak centre"),
                  ("interp_top_sequences", "Per-base importance, top test peaks"),
                  ("interp_cnn_kmers", "Most important CNN k-mers"), ("interp_cnn_filters", "CNN filter motifs"),
                  ("interp_lr_kmers", "Logistic regression k-mers"), ("interp_streme_motifs", "STREME motifs")]


# ─────────────────────────────────────────────────────────────────────────────
# Composition figure
# ─────────────────────────────────────────────────────────────────────────────

def plot_composition(pos_df: pd.DataFrame, neg_df: pd.DataFrame, fig_dir: Path, name: str) -> Optional[Path]:
    """GC content and length of positives vs negatives (the QC that matching is meant to pass)."""
    if not len(pos_df) or not len(neg_df) or "sequence" not in pos_df or "sequence" not in neg_df:
        return None
    fig_dir.mkdir(parents=True, exist_ok=True)
    pg = pos_df["sequence"].map(gc_fraction) * 100
    ng = neg_df["sequence"].map(gc_fraction) * 100
    pl, nl = pos_df["sequence"].str.len(), neg_df["sequence"].str.len()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(0, 100, 41)
    axes[0].hist(pg, bins=bins, alpha=0.6, density=True, color="#2196F3", label=f"Peaks (mean {pg.mean():.1f}%)")
    axes[0].hist(ng, bins=bins, alpha=0.6, density=True, color="#F44336", label=f"Negatives (mean {ng.mean():.1f}%)")
    axes[0].set_xlabel("GC content (%)"); axes[0].set_ylabel("Density"); axes[0].legend(fontsize=9)
    axes[0].set_title(f"GC content — {name}")
    lo, hi = int(min(pl.min(), nl.min())), int(max(pl.max(), nl.max()))
    lbins = np.arange(lo, hi + 2) if hi - lo <= 60 else 40
    axes[1].hist(pl, bins=lbins, alpha=0.6, density=True, color="#2196F3", label="Peaks")
    axes[1].hist(nl, bins=lbins, alpha=0.6, density=True, color="#F44336", label="Negatives")
    axes[1].set_xlabel("Length (bp)"); axes[1].set_ylabel("Density"); axes[1].legend(fontsize=9)
    axes[1].set_title(f"Length — {name}")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = fig_dir / "composition.png"
    plt.savefig(path, dpi=130)
    plt.close()
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Warnings
# ─────────────────────────────────────────────────────────────────────────────

def collect_warnings(results: Dict[str, Any], match: str = "gc") -> List[str]:
    """Things a reader should know before trusting the headline numbers."""
    w: List[str] = []
    m = results.get("metrics", {})
    gc = m.get("gc_baseline", {}).get("roc_auc")
    if gc is not None and gc > 0.6:
        w.append(f"GC content alone separates peaks from negatives (AUC {gc:.3f}). Part of the models' performance "
                 "may be composition: use gc-matched negatives and check the region and strand QC.")
    di = m.get("dinuc_baseline", {}).get("roc_auc")
    if di is not None and di > 0.7:
        why = ("even with dinucleotide-matched negatives, which points to motif content shifting composition"
               if match == "dinucleotide" else
               "either negatives differ in composition beyond GC (try negatives.match: dinucleotide) or a strong "
               "motif shifts composition")
        w.append(f"Dinucleotide composition alone reaches AUC {di:.3f}, {why}. Compare the models with this "
                 "baseline rather than with 0.5.")
    comps = results.get("comparisons") or {}
    for key, label in (("cnn_vs_gc_baseline", "GC"), ("cnn_vs_dinuc_baseline", "dinucleotide")):
        d = comps.get(key)
        if d and not np.isnan(d.get("ci_low", np.nan)) and d["ci_low"] <= 0:
            w.append(f"The CNN does not significantly beat the {label} baseline "
                     f"(difference {d['diff']:+.3f}, 95% CI [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]).")
    for q in (results.get("negatives_qc") or {}).get("warnings", []):
        w.append(f"Negatives QC: {q}")
    mt = results.get("matching") or {}
    if mt.get("fraction_unmatched", 0) > 0.05:
        w.append(f"{100 * mt['fraction_unmatched']:.1f}% of peaks got no matched negative and are left out of "
                 "the paired splits (unmatched_peaks.csv); the test set may not represent all peaks.")
    lk = (results.get("leakage") or {}).get("test", {})
    if lk.get("fraction_flagged", 0) > 0.05 and (results.get("leakage") or {}).get("mode") == "report":
        w.append(f"{100 * lk['fraction_flagged']:.1f}% of test sequences resemble training sequences; rerun with "
                 "split.leakage: remove and compare.")
    ex = results.get("expression") or {}
    if ex.get("positives_in_expressed_genes", 1) < 0.8:
        w.append(f"Only {100 * ex['positives_in_expressed_genes']:.0f}% of genic peaks fall in genes called "
                 "expressed: check the expression data's cell line and negatives.min_tpm.")
    n_units = (results.get("bootstrap") or {}).get("n_units")
    n_test = results.get("n_test") or len(results.get("test_labels") or [])
    if n_test and n_test < 200:
        w.append(f"Small test set ({n_test:,} sequences); confidence intervals are wide.")
    elif n_units and n_units < 50:
        w.append(f"Only {n_units} bootstrap units (e.g. genes) in the test set; confidence intervals are approximate.")
    ss = results.get("seed_summary") or {}
    sd = ss.get("cnn", {}).get("roc_auc", {}).get("sd")
    if sd is not None and sd > 0.02:
        w.append(f"CNN ROC-AUC varies across seeds (SD {sd:.3f}); report the mean over seeds.")
    return w


# ─────────────────────────────────────────────────────────────────────────────
# HTML helpers
# ─────────────────────────────────────────────────────────────────────────────

def _e(x: Any) -> str:
    return html.escape(str(x))


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, (float, np.floating)):
        return "—" if np.isnan(v) else f"{v:.{digits}f}"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return str(v)


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]], cls: str = "") -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _kv(rows: Sequence[Sequence[Any]]) -> str:
    return '<table class="kv"><tbody>' + "".join(
        f"<tr><th>{_e(k)}</th><td>{v}</td></tr>" for k, v in rows) + "</tbody></table>"


def _img(path: Path, caption: str) -> str:
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure><img alt="{_e(caption)}" src="data:image/png;base64,{data}">'
            f"<figcaption>{_e(caption)}</figcaption></figure>")


def _ci(m: Dict[str, Any], key: str) -> str:
    v, ci = m.get(key), m.get(f"{key}_ci")
    if v is None:
        return "—"
    if ci and not any(np.isnan(c) for c in ci):
        return f"{v:.3f} <span class=\"ci\">[{ci[0]:.3f}–{ci[1]:.3f}]</span>"
    return f"{v:.3f}"


# ─────────────────────────────────────────────────────────────────────────────
# Sections
# ─────────────────────────────────────────────────────────────────────────────

def _summary(results: Dict[str, Any], cfg: Config, kind: str) -> str:
    m = results.get("metrics", {})
    cards = []
    for key in ("cnn", "lr", "ensemble", "gc_baseline", "dinuc_baseline"):
        if key in m:
            cls = "card base" if "baseline" in key else "card"
            cards.append(f'<div class="{cls}"><div class="lab">{_e(MODEL_LABELS[key])}</div>'
                         f'<div class="val">{m[key]["roc_auc"]:.3f}</div><div class="sub">ROC-AUC '
                         f'{_ci_text(m[key])}</div></div>')
    b = results.get("bootstrap") or {}
    facts = [("Held-out test sequences", _fmt(results.get("n_test") or len(results.get("test_labels") or []))),
             ("Test chromosomes", _e(" ".join(cfg.split.test_chroms))),
             ("Bootstrap unit", _e(f"{b.get('unit', '—')} ({_fmt(b.get('n_units'))} units, "
                                   f"{_fmt(b.get('n_resamples'))} resamples)"))]
    if results.get("negative_strategy"):
        strat = results["negative_strategy"]
        if strat == "gc-matched":
            strat = "matched to each peak (closest " + ("dinucleotide composition" if cfg.negatives.match == "dinucleotide"
                                                       else "GC content") + ")"
        facts.append(("Negatives", _e(strat)))
    if kind == "evaluate" and results.get("models"):
        mo = results["models"]
        own = mo.get("test_roc_auc_on_training_dataset") or {}
        facts.insert(0, ("Models", _e(f"{mo.get('name')} ({mo.get('dir')})")))
        if own:
            facts.append(("ROC-AUC on the models' own test set",
                          _e(", ".join(f"{MODEL_LABELS.get(k, k)} {v:.3f}" for k, v in own.items()
                                       if k in ("cnn", "lr", "ensemble")))))
    verdict = interpret_auc(results["mean_auc"]) if results.get("mean_auc") is not None else ""
    return (f'<section id="summary"><h2>Summary</h2><div class="cards">{"".join(cards)}</div>'
            f'<p class="verdict">{_e(verdict)}</p>{_kv(facts)}</section>')


def _ci_text(m: Dict[str, Any]) -> str:
    ci = m.get("roc_auc_ci")
    return f"[{ci[0]:.3f}–{ci[1]:.3f}]" if ci and not any(np.isnan(c) for c in ci) else ""


def _warnings(ws: List[str]) -> str:
    if not ws:
        return ('<section id="warnings"><div class="ok">No warnings: baselines, negatives QC, matching, leakage '
                'and test-set size all look reasonable.</div></section>')
    items = "".join(f"<li>{_e(w)}</li>" for w in ws)
    return f'<section id="warnings"><div class="warn"><h3>Check before relying on these results</h3><ul>{items}</ul></div></section>'


def _data_section(results: Dict[str, Any], fig_dir: Path) -> str:
    parts = ['<section id="data"><h2>Data and negatives</h2>']
    gp, gn = results.get("gc_positive"), results.get("gc_negative")
    rows = []
    if gp is not None:
        rows.append(("Mean GC, peaks / negatives", f"{gp:.1f}% / {gn:.1f}%"))
    mt = results.get("matching") or {}
    if "n_unmatched" in mt:
        rows += [("Peaks without a matched negative", f"{mt['n_unmatched']:,} of {mt['n_peaks']:,} "
                                                       f"({100 * mt['fraction_unmatched']:.1f}%)"),
                 ("GC difference within pairs (median / 95th pct / max, points)",
                  f"{100 * mt['pair_gc_diff_median']:.1f} / {100 * mt['pair_gc_diff_p95']:.1f} / "
                  f"{100 * mt['pair_gc_diff_max']:.1f}")]
        if "pair_dinuc_dist_median" in mt:
            rows.append(("Dinucleotide L1 distance within pairs (median / 95th pct)",
                         f"{mt['pair_dinuc_dist_median']:.3f} / {mt['pair_dinuc_dist_p95']:.3f}"))
    bal = results.get("balance") or {}
    if bal:
        rows.append(("Balancing", _e(bal.get("mode", ""))))
        for sp in ("train", "val", "test"):
            if sp in bal:
                s = bal[sp]
                rows.append((f"{sp.capitalize()} pairs", f"{s['kept_pairs']:,} (dropped {s['positives_dropped']:,} "
                                                        f"peaks / {s['negatives_dropped']:,} negatives; "
                                                        f"{s['n_genes']:,} genes)"))
    ex = results.get("expression") or {}
    if ex:
        crit = f"mean TPM ≥ {ex['min_tpm']:g}" if ex.get("kind") == "table" else "gene list"
        rows.append(("Expressed genes", f"{ex.get('n_gtf_genes', 0):,} found in the GTF ({_e(crit)})"))
        for k, v in (ex.get("region_bp") or {}).items():
            frac = v["after"] / v["before"] if v["before"] else 0
            rows.append((f"Negative regions kept ({k})", f"{v['after'] / 1e6:,.1f} of {v['before'] / 1e6:,.1f} Mb "
                                                         f"({100 * frac:.0f}%)"))
        if "positives_in_expressed_genes" in ex:
            rows.append(("Genic peaks in expressed genes", f"{100 * ex['positives_in_expressed_genes']:.1f}%"))
    xc = results.get("exclusion") or {}
    if xc:
        rows.append(("Excluded from negatives", f"{xc['n_intervals']:,} merged intervals ({xc['bp'] / 1e6:.2f} Mb"
                                                + (f", padding {xc['padding']} bp" if xc.get("padding") else "") + ")"))
    lk = results.get("leakage") or {}
    if lk.get("test"):
        t = lk["test"]
        rows.append(("Test sequences resembling training", f"{t['n_flagged']:,} / {t['n_sequences']:,} "
                                                           f"({100 * t['fraction_flagged']:.1f}%; mode {_e(lk.get('mode'))})"))
    parts.append(_kv(rows))
    qc = results.get("negatives_qc")
    if qc:
        regions = list(qc["positives"])
        parts.append("<h3>Region class and strand: peaks vs negatives</h3>")
        parts.append(_table(["", "Peaks", "Negatives"],
                            [(_e(r), f"{100 * qc['positives'][r]:.1f}%", f"{100 * qc['negatives'][r]:.1f}%")
                             for r in regions]))
    parts.append(_img(fig_dir / "composition.png", "GC content and length of peaks and negatives"))
    parts.append("</section>")
    return "".join(parts)


def _performance(results: Dict[str, Any], fig_dir: Path) -> str:
    m = results.get("metrics", {})
    rows = []
    for key in ("cnn", "lr", "ensemble", "gc_baseline", "dinuc_baseline"):
        if key not in m:
            continue
        r = m[key]
        rows.append((_e(MODEL_LABELS[key]), _ci(r, "roc_auc"), _ci(r, "pr_auc"), _fmt(r.get("precision")),
                     _fmt(r.get("recall")), _fmt(r.get("f1")), _fmt(r.get("mcc")), _fmt(r.get("brier"))))
    parts = ['<section id="performance"><h2>Performance on held-out test chromosomes</h2>',
             _table(["Model", "ROC-AUC [95% CI]", "PR-AUC [95% CI]", "Precision", "Recall", "F1", "MCC", "Brier"],
                    rows, "num")]
    comps = results.get("comparisons") or {}
    if comps:
        crow = []
        for k, d in comps.items():
            sig = not np.isnan(d["ci_low"]) and (d["ci_low"] > 0 or d["ci_high"] < 0)
            a_, b_ = k.split("_vs_")
            crow.append((_e(f"{MODEL_LABELS.get(a_, a_)} vs {MODEL_LABELS.get(b_, b_)}"), f"{d['diff']:+.3f}",
                         f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]",
                         '<span class="yes">significant</span>' if sig else '<span class="no">not significant</span>'))
        parts += ["<h3>Paired comparisons (ROC-AUC difference)</h3>",
                  _table(["Comparison", "Difference", "95% CI", ""], crow, "num")]
    ss = results.get("seed_summary")
    if ss:
        srow = [(_e(MODEL_LABELS.get(k, k)), f"{v['roc_auc']['mean']:.3f} ± {v['roc_auc']['sd']:.3f}",
                 f"{v['pr_auc']['mean']:.3f} ± {v['pr_auc']['sd']:.3f}") for k, v in ss.items()]
        parts += [f"<h3>Across {len(results.get('seeds') or [])} training seeds (mean ± SD)</h3>",
                  _table(["Model", "ROC-AUC", "PR-AUC"], srow, "num")]
    parts.append('<div class="figs">' + "".join(_img(fig_dir / f"{f}.png", c) for f, c in PERFORMANCE_FIGURES) + "</div>")
    parts.append("</section>")
    return "".join(parts)


def _interpretation(results: Dict[str, Any], fig_dir: Path) -> str:
    from .reporting import interpretation_lines
    summary = results.get("interpretation")
    if not summary:
        return ""
    parts = ['<section id="interpretation"><h2>What the models learned</h2>',
             "<ul>" + "".join(f"<li>{_e(l)}</li>" for l in interpretation_lines(summary)) + "</ul>"]
    known = summary.get("known_motifs") or []
    if known:
        parts.append("<h3>Known motifs: peaks vs matched negatives</h3>")
        parts.append(_table(["Motif", "IUPAC", "% peaks", "% negatives", "Odds ratio", "q"],
                            [(_e(k["motif"]), _e(k.get("iupac", "")), f"{100 * k['frac_pos']:.1f}",
                              f"{100 * k['frac_neg']:.1f}", f"{k['odds_ratio']:.2f}", f"{k['q_value']:.1e}")
                             for k in known], "num"))
    tt = summary.get("tomtom") or {}
    if tt.get("status") == "ok" and tt.get("matches"):
        parts.append(f"<h3>Learned motifs matching known RBP motifs ({_e(tt.get('database'))})</h3>")
        parts.append(_table(["Learned motif", "Source", "Consensus", "Best match", "q"],
                            [(_e(r["query"]), _e(r.get("query_source", "")), _e(r.get("query_consensus", "")),
                              _e(r.get("target_name") or r.get("target")), f"{r['q_value']:.1e}")
                             for r in tt["matches"][:15]], "num"))
    parts.append('<div class="figs">' + "".join(_img(fig_dir / f"{f}.png", c) for f, c in INTERP_FIGURES) + "</div>")
    parts.append("</section>")
    return "".join(parts)


def _predictions(pos_df: Optional[pd.DataFrame], n: int = 20) -> str:
    if pos_df is None or "cnn_prob" not in pos_df or "split" not in pos_df:
        return ""
    test = pos_df[pos_df["split"] == "test"].sort_values("mean_prob", ascending=False).head(n)
    if test.empty:
        return ""
    rows = [(_e(f"{r.chrom}:{r.start}-{r.end}({r.strand})"), _e(getattr(r, "gene_name", "") or ""),
             _e(getattr(r, "region_type", "") or ""), f"{r.cnn_prob:.3f}", f"{r.lr_prob:.3f}", f"{r.mean_prob:.3f}")
            for r in test.itertuples()]
    return ('<section id="predictions"><h2>Top-scoring held-out peaks</h2>'
            f"<p>The {len(test)} highest-scoring peaks on the test chromosomes (scores on training chromosomes are "
            "optimistic and are not shown). All peaks: the predictions CSV.</p>"
            + _table(["Peak", "Gene", "Region", "CNN", "LR", "Mean"], rows, "num") + "</section>")


def _methods(methods: Dict[str, str]) -> str:
    labels = [("input", "Input"), ("neg", "Negatives"), ("seq", "Sequences"), ("split", "Splits"),
              ("cnn", "CNN"), ("lr", "Logistic regression"), ("interp", "Interpretation"), ("eval", "Evaluation")]
    body = "".join(f"<h3>{_e(lab)}</h3><p>{_e(methods[k])}</p>" for k, lab in labels if methods.get(k))
    return f'<section id="methods"><h2>Methods</h2>{body}</section>'


def _reproducibility(cfg: Config, out_dir: Path) -> str:
    info_path = out_dir / "run_info.json"
    versions = json.loads(info_path.read_text()).get("versions", {}) if info_path.exists() else {}
    cfg_yaml = yaml.safe_dump(cfg.to_dict(), sort_keys=False, default_flow_style=None)
    files = sorted(p.name for p in out_dir.iterdir() if p.is_file() and not p.name.startswith("_"))
    return ('<section id="reproducibility"><h2>Configuration and versions</h2>'
            + _kv([(k, _e(v)) for k, v in versions.items()])
            + f"<details><summary>Full configuration</summary><pre>{_e(cfg_yaml)}</pre></details>"
            + f"<details><summary>Files in this results folder</summary><pre>{_e(chr(10).join(files))}</pre></details>"
            + "</section>")


CSS = """
body{font:15px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#1d232a;max-width:1100px;
margin:0 auto;padding:24px 28px 60px;background:#fff}
h1{font-size:26px;margin:0 0 4px} h2{font-size:20px;margin:36px 0 12px;padding-bottom:6px;border-bottom:1px solid #e3e6ea}
h3{font-size:16px;margin:22px 0 8px} .meta{color:#5b6670;font-size:13px}
nav{margin:14px 0 6px;font-size:13px} nav a{margin-right:14px;color:#2a5db0;text-decoration:none}
.cards{display:flex;flex-wrap:wrap;gap:12px;margin:8px 0 12px}
.card{border:1px solid #d7dde3;border-radius:8px;padding:10px 14px;min-width:150px}
.card.base{background:#f6f7f9} .card .lab{font-size:12px;color:#5b6670;text-transform:uppercase;letter-spacing:.03em}
.card .val{font-size:26px;font-weight:600} .card .sub{font-size:12px;color:#5b6670}
.verdict{font-weight:500}
table{border-collapse:collapse;margin:8px 0 14px;font-size:14px} th,td{padding:5px 10px;border-bottom:1px solid #eceff2;text-align:left;vertical-align:top}
thead th{background:#f3f5f7;font-weight:600} table.num td:not(:first-child){font-variant-numeric:tabular-nums}
table.kv th{font-weight:500;color:#3d4750;width:42%}
.ci{color:#6b7680;font-size:12px} .yes{color:#1b7a3d;font-weight:600} .no{color:#9a6700}
.warn{border:1px solid #e9b949;background:#fff8e6;border-radius:8px;padding:6px 16px}
.warn h3{margin:8px 0 4px;color:#7a5200} .ok{border:1px solid #9cd3ae;background:#effaf2;border-radius:8px;padding:10px 16px}
.figs{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:14px}
figure{margin:10px 0} figure img{max-width:100%;border:1px solid #eceff2;border-radius:4px}
figcaption{font-size:13px;color:#5b6670}
pre{background:#f6f7f9;padding:12px;border-radius:6px;overflow:auto;font-size:12px}
details{margin:8px 0} summary{cursor:pointer;color:#2a5db0}
@media print{nav{display:none} .figs{display:block} h2{page-break-after:avoid}}
"""


def write_html_report(results: Dict[str, Any], cfg: Config, out_dir: Path, methods: Dict[str, str],
                      pos_df: Optional[pd.DataFrame] = None, kind: str = "run") -> Path:
    """Write <name>_report.html into `out_dir` and return its path."""
    fig_dir = out_dir / "figures"
    title = ("Model evaluation: " if kind == "evaluate" else "RBP binding analysis: ") + cfg.name
    ws = collect_warnings(results, cfg.negatives.match)
    sections = [_summary(results, cfg, kind), _warnings(ws), _data_section(results, fig_dir),
                _performance(results, fig_dir), _interpretation(results, fig_dir), _predictions(pos_df),
                _methods(methods), _reproducibility(cfg, out_dir)]
    nav_items = [("summary", "Summary"), ("data", "Data"), ("performance", "Performance")]
    if results.get("interpretation"):
        nav_items.append(("interpretation", "Interpretation"))
    if sections[5]:
        nav_items.append(("predictions", "Top peaks"))
    nav_items += [("methods", "Methods"), ("reproducibility", "Configuration")]
    nav = "".join(f'<a href="#{a}">{_e(t)}</a>' for a, t in nav_items)
    doc = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
           f'content="width=device-width,initial-scale=1"><title>{_e(title)}</title><style>{CSS}</style></head><body>'
           f"<h1>{_e(title)}</h1><div class=\"meta\">rbp-pipeline v{_e(__version__)} · "
           f"{_e(datetime.now().strftime('%d %b %Y %H:%M'))} · input {_e(Path(cfg.input).name)}</div>"
           f"<nav>{nav}</nav>" + "".join(sections) + "</body></html>")
    path = out_dir / f"{cfg.name}_report.html"
    path.write_text(doc, encoding="utf-8")
    log.info(f"  HTML report saved   : {path}" + (f" ({len(ws)} warning{'s' if len(ws) != 1 else ''})" if ws else ""))
    return path
