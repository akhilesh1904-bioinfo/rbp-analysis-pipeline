"""Run the whole analysis from a validated Config."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

from . import __version__
from .annotation import annotate_regions, cache_dir_for, log_breakdown, region_beds_from_gtf, skip_annotation
from .config import Config, validate
from .dataset import assign_splits, balance_splits_grouped
from .genome import Genome, check_assembly, check_peaks_within_genome, check_reference_naming
from .leakage import check_leakage
from .models import DEVICE, set_seed
from .negative_sampling import (build_exclusion_bed, gc_summary, generate_candidates, log_matching, matching_report, region_qc,
                                select_gc_matched)
from .preprocessing import read_bed, validate_bed, write_cleaned_bed
from .html_report import plot_composition, write_html_report
from .reporting import (generate_word_report, make_plots, methods_text, save_metrics, save_predictions,
                        save_run_info)
from .sequence_extraction import extract_sequences, write_fasta
from .inference import save_models
from .training import train_and_score

log = logging.getLogger("rbp_pipeline")


def setup_logging(out_dir: Path) -> None:
    """Log plain messages to the console and to <out_dir>/pipeline.log."""
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter("%(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "pipeline.log", mode="w")):
        handler.setFormatter(fmt)
        log.addHandler(handler)


def _start(cfg: Config, title: str) -> Path:
    validate(cfg)
    out_dir = cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)
    setup_logging(out_dir)
    set_seed(cfg.seed)

    log.info("=" * 65)
    log.info(f"  {title} v{__version__}")
    log.info(f"  Protein      : {cfg.name}")
    log.info(f"  Input        : {cfg.input}")
    log.info(f"  Genome       : {cfg.reference.genome}")
    n = cfg.negatives
    neg_desc = (f"provided {n.bed}" if n.bed else
                f"{n.strategy}, from {'GTF ' + '/'.join(n.region_classes) if n.source == 'gtf' else 'genes_bed'}"
                + (", same strand" if n.strand_aware else "") + (", same region class" if n.match_region else ""))
    log.info(f"  Negatives    : {neg_desc}")
    log.info(f"  Test chroms  : {cfg.split.test_chroms}")
    log.info(f"  Val chroms   : {cfg.split.val_chroms}")
    log.info(f"  Device       : {DEVICE}")
    log.info("=" * 65)
    log.info(f"  Output dir   : {out_dir}")
    save_run_info(cfg, out_dir)
    return out_dir


def prepare_data(cfg: Config, out_dir: Path) -> Dict[str, Any]:
    """Steps 1-3: peaks, negatives, sequences, QC, splits, leakage check and balancing."""
    n = cfg.negatives
    genome = Genome(Path(cfg.reference.genome))
    regions_bed = None if (n.bed or n.source == "gtf") else Path(cfg.reference.genes_bed)
    check_reference_naming(genome, regions_bed)
    gtf = Path(cfg.reference.gtf) if cfg.reference.gtf else None
    cache = cache_dir_for(cfg.output_dir)
    check_assembly(genome, cfg.reference.assembly)

    # 1. Peaks
    peaks_df = validate_bed(Path(cfg.input), out_dir, cfg.peaks.min_log2fc, cfg.peaks.min_log10p, cfg.peaks.window)
    n_before = len(peaks_df)
    peaks_df = check_peaks_within_genome(peaks_df, genome)
    if len(peaks_df) != n_before:
        write_cleaned_bed(peaks_df, out_dir)

    # Region annotation of positives (needed early for region-matched negatives and the region QC)
    pos_annot = None
    if gtf and (cfg.steps.annotation or (n.qc and not n.bed) or n.match_region or n.expressed_genes):
        pos_annot = annotate_regions(peaks_df, gtf, out_dir, cache, quiet=True)[
            ["peak_id", "region_type", "gene_name", "gene_type", "antisense"]]

    # 2. Negatives (candidates)
    neg_bed = out_dir / f"{cfg.name}_negatives.bed"
    expression, exclusion = None, None
    if cfg.negatives.bed:
        strategy = "provided"
        log.info(f"\n[2/9] Using provided negatives: {cfg.negatives.bed}")
        neg_df = read_bed(Path(cfg.negatives.bed), "neg")
    else:
        log.info("\n[2/9] Generating negatives...")
        strategy = n.strategy
        rounds = n.gc_candidates if strategy == "gc-matched" else 1
        groups = None
        if n.source == "gtf":
            beds = region_beds_from_gtf(gtf, cache)
            regions = {c: beds[c] for c in n.region_classes}
            if n.match_region:
                groups = dict(zip(pos_annot["peak_id"], pos_annot["region_type"]))
        else:
            regions = regions_bed
        if n.expressed_genes:
            regions, expression = _expression_regions(cfg, regions, gtf, pos_annot, out_dir, cache)
        exclude_bed = out_dir / "negatives_exclude.bed"
        exclusion = build_exclusion_bed(exclude_bed, out_dir / "peaks_cleaned.bed", Path(cfg.input),
                                        n.exclude, n.exclude_padding, genome.chrom_sizes())
        generate_candidates(out_dir / "peaks_cleaned.bed", genome, regions, neg_bed, rounds, cfg.seed,
                            strand_aware=n.strand_aware, peak_groups=groups, exclude_bed=exclude_bed, header=False)
        neg_df = read_bed(neg_bed, "neg")

    # 3. Sequences (+ GC matching)
    pos_df, neg_df = extract_sequences(peaks_df, neg_df, genome, out_dir, cfg.model.max_len)
    if strategy == "gc-matched":
        log.info(f"  Selecting {'dinucleotide' if n.match == 'dinucleotide' else 'GC'}-matched negatives "
                 f"from {len(neg_df):,} candidates...")
        neg_df = select_gc_matched(pos_df, neg_df, n.max_gc_diff, n.match)
        neg_df[["chrom", "start", "end", "source_peak"]].assign(score=0, strand=neg_df["strand"]) \
            .to_csv(neg_bed, sep="\t", index=False, header=False)
        write_fasta(neg_df, "neg_id", out_dir / "negatives.fa")
        log.info(f"  GC-matched negatives: {len(neg_df):,}")
    pos_gc, neg_gc = gc_summary(pos_df, neg_df)
    matching, unmatched = matching_report(pos_df, neg_df, pos_annot)
    log_matching(matching)
    if "n_unmatched" in matching:
        unmatched.to_csv(out_dir / "unmatched_peaks.csv", index=False)

    # Region / strand QC of the negatives
    negatives_qc = None
    if n.qc and gtf and pos_annot is not None:
        neg_df = annotate_regions(neg_df, gtf, out_dir, cache, id_col="neg_id", quiet=True)
        negatives_qc = region_qc(pos_annot[pos_annot["peak_id"].isin(pos_df["peak_id"])], neg_df)
        _save_qc(negatives_qc, out_dir / "negatives_qc.csv")
    elif n.qc and not gtf:
        log.info("  Region QC skipped (needs reference.gtf)")

    # 4. Splits (+ leakage check) + models
    pos_df, neg_df = assign_splits(pos_df, neg_df, cfg.split.test_chroms, cfg.split.val_chroms)
    pos_df, neg_df, leakage, leaks = check_leakage(pos_df, neg_df, cfg.split.leakage, cfg.split.leakage_kmer)
    leaks.to_csv(out_dir / "leakage_flags.csv", index=False)
    gene_of = dict(zip(pos_annot["peak_id"], pos_annot["gene_name"])) if pos_annot is not None else None
    data, groups, balance = balance_splits_grouped(pos_df, neg_df, cfg.seed, cfg.split.balance, gene_of)
    test_groups = _bootstrap_groups(cfg, groups["test"], balance["mode"], gene_of is not None)
    chroms_by_split = {sp: sorted(set(pos_df.loc[pos_df["split"] == sp, "chrom"])) for sp in ("train", "val", "test")}
    summary = dict(negative_strategy=strategy, gc_positive=pos_gc, gc_negative=neg_gc,
                   n_test=len(data["test"][1]), leakage=leakage, negatives_qc=negatives_qc,
                   matching=matching, balance=balance, expression=expression, exclusion=exclusion)
    return {"pos_df": pos_df, "neg_df": neg_df, "pos_annot": pos_annot, "data": data, "groups": groups,
            "test_groups": test_groups, "chroms_by_split": chroms_by_split, "summary": summary}


def run(cfg: Config) -> Dict[str, Any]:
    out_dir = _start(cfg, "RBP ANALYSIS PIPELINE")
    prep = prepare_data(cfg, out_dir)
    pos_df, neg_df, pos_annot, data = prep["pos_df"], prep["neg_df"], prep["pos_annot"], prep["data"]
    results = train_and_score(data, cfg, out_dir, prep["test_groups"])
    results.update(prep["summary"])
    save_models(results, cfg, prep["chroms_by_split"], out_dir)
    save_test_scores(prep, results, out_dir / f"{cfg.name}_test_scores.csv")
    plot_composition(pos_df, neg_df, out_dir / "figures", cfg.name)

    # 5-8. Outputs
    make_plots(results, out_dir, cfg.name)
    log.info("\n[6/9] Annotating genomic regions...")
    if not cfg.steps.annotation:
        pos_df = skip_annotation(pos_df, "steps.annotation is false")
    elif pos_annot is None:
        pos_df = skip_annotation(pos_df, "no reference.gtf given")
    else:
        pos_df = pos_df.merge(pos_annot, on="peak_id", how="left")
        log_breakdown(pos_df)
    pos_df = save_predictions(pos_df, results, cfg, out_dir)
    if cfg.steps.interpretation:
        from .interpretation import run_interpretation
        results["interpretation"] = run_interpretation(pos_df, neg_df, data, results, cfg, out_dir)
    else:
        log.info("\n[8/9] Interpretation skipped (steps.interpretation is false)")
    save_metrics(results, out_dir, cfg.name)

    log.info("\n[9/9] Reports...")
    if cfg.steps.html_report:
        results["html_report"] = str(write_html_report(results, cfg, out_dir, methods_text(cfg, results, len(pos_df)),
                                                       pos_df, kind="run"))
    if cfg.steps.report:
        generate_word_report(pos_df, results, cfg, out_dir)
    else:
        log.info("  Word report skipped (steps.report is false)")

    log.info("\n" + "=" * 65)
    log.info("  DONE")
    log.info("=" * 65)
    log.info(f"  CNN  AUC : {results['cnn_auc']:.4f}")
    log.info(f"  LR   AUC : {results['lr_auc']:.4f}")
    log.info(f"  Mean AUC : {results['mean_auc']:.4f}")
    log.info(f"  GC-only  : {results['gc_auc']:.4f}  (baseline)")
    log.info(f"\n  Results  : {out_dir}")
    log.info("=" * 65)
    return results


def evaluate(cfg: Config, model_dir: Path) -> Dict[str, Any]:
    """
    Test saved models on another dataset (e.g. the same protein in another cell line) without
    retraining them. `cfg` describes the new dataset; its peaks, negatives and pairing are built
    exactly as in `run`, but the split chromosomes are taken from the models, and only the new
    dataset's test chromosomes (never seen by the models) are scored.
    """
    from .inference import load_models, score_sequences
    from .models import train_composition_baseline
    from .training import _log_metrics, score_test

    models = load_models(Path(model_dir))
    card = models["card"]
    notes = []
    for key in ("test_chroms", "val_chroms"):
        if list(getattr(cfg.split, key)) != card["split"][key]:
            notes.append(f"split.{key} set to the models' {card['split'][key]} (was {getattr(cfg.split, key)})")
            setattr(cfg.split, key, list(card["split"][key]))
    cfg.model.max_len = card["model"]["max_len"]
    if cfg.peaks.window != card["peaks"]["window"]:
        notes.append(f"peaks.window is {cfg.peaks.window} but the models were trained with "
                     f"{card['peaks']['window']}; scores may not be comparable")
    out_dir = _start(cfg, "RBP MODEL EVALUATION")
    log.info(f"  Models       : {card['name']} from {models['dir']} (v{card['rbp_pipeline_version']})")
    for note in notes:
        log.info(f"  Note: {note}")
    prep = prepare_data(cfg, out_dir)
    data = prep["data"]

    log.info("\n[4/9] Scoring the held-out test chromosomes with the saved models...")
    test_seqs, labels = data["test"]
    scores = score_sequences(models, test_seqs)
    # the composition baseline is refit on the new dataset's training chromosomes: it measures how
    # separable this dataset's positives and negatives are by composition alone
    comp = train_composition_baseline(*data["train"], seed=cfg.seed)
    results = score_test(scores, test_seqs, labels, comp, cfg, prep["test_groups"])
    results.update(prep["summary"])
    results["models"] = {"dir": str(models["dir"]), "name": card["name"], "trained_on": card.get("input"),
                         "test_roc_auc_on_training_dataset": card.get("test_roc_auc")}
    _log_metrics(results["metrics"], results["comparisons"], None, cfg.evaluation.bootstrap > 0)
    orig = card.get("test_roc_auc") or {}
    if orig:
        log.info("\n  ROC-AUC on the models' own test set vs this dataset:")
        for k in ("cnn", "lr", "ensemble"):
            if k in orig:
                log.info(f"    {k:<10}: {orig[k]:.3f} -> {results['metrics'][k]['roc_auc']:.3f}")

    make_plots(results, out_dir, cfg.name)
    plot_composition(prep["pos_df"], prep["neg_df"], out_dir / "figures", cfg.name)
    save_test_scores(prep, results, out_dir / f"{cfg.name}_test_scores.csv")
    save_metrics(results, out_dir, cfg.name)
    if cfg.steps.html_report:
        methods = methods_text(cfg, results, len(prep["pos_df"]))
        methods["cnn"] = methods["lr"] = methods["interp"] = ""
        methods["models"] = ""
        methods["eval"] = (f"Saved models from {models['dir']} ({card['name']}, trained on {card.get('input')}) "
                           "scored without retraining. " + methods["eval"]
                           + " The dinucleotide baseline was refit on this dataset's training chromosomes.")
        results["html_report"] = str(write_html_report(results, cfg, out_dir, methods, None, kind="evaluate"))
    log.info(f"\n  Results  : {out_dir}")
    return results


def save_test_scores(prep: Dict[str, Any], results: Dict[str, Any], path: Path) -> None:
    """Every test sequence with its label, pair / gene group and all model and baseline scores (used by compare)."""
    import pandas as pd
    seqs, labels = prep["data"]["test"]
    df = pd.DataFrame({"label": labels, "pair": prep["groups"]["test"]["pair"], "gene_group": prep["groups"]["test"]["gene"],
                       "cnn_prob": results["cnn_probs"], "lr_prob": results["lr_probs"], "mean_prob": results["mean_probs"],
                       "gc_baseline": results["gc_scores"]})
    if results.get("dinuc_scores") is not None:
        df["dinuc_baseline"] = results["dinuc_scores"]
    df["sequence"] = seqs
    df.to_csv(path, index=False)
    log.info(f"  Test-set scores     : {path}")


def _save_qc(qc: Dict[str, Any], path: Path) -> None:
    import pandas as pd
    rows = [{"region": k, "positives": qc["positives"][k], "negatives": qc["negatives"][k]} for k in qc["positives"]]
    pd.DataFrame(rows).to_csv(path, index=False)


def _bootstrap_groups(cfg: Config, test: Dict[str, List[str]], balance_mode: str, have_genes: bool):
    """Bootstrap unit label per test sequence, or None to resample sequences individually."""
    unit = cfg.evaluation.bootstrap_unit
    if unit == "sequence":
        return None
    if balance_mode != "paired":
        log.info(f"  Note: evaluation.bootstrap_unit: {unit} needs paired balancing; resampling sequences instead")
        return None
    if unit == "gene" and not have_genes:
        log.info("  Note: evaluation.bootstrap_unit: gene needs reference.gtf; resampling pairs instead")
        return test["pair"]
    return test[unit]


def _expression_regions(cfg: Config, regions, gtf: Path, pos_annot, out_dir: Path, cache: Path):
    """Clip the negative regions to genes expressed in the cell line; returns (regions, summary)."""
    from .expression import (bp_total, expressed_gene_bed, positive_expression_qc, read_expressed_genes,
                             restrict_regions)
    n = cfg.negatives
    log.info("  Restricting negatives to expressed genes...")
    genes, info = read_expressed_genes(n.expressed_genes, n.min_tpm, n.tpm_column)
    work = out_dir / "_expression"
    work.mkdir(exist_ok=True)
    bed, names, n_found = expressed_gene_bed(gtf, genes, work / "expressed_genes.bed", cache)
    info.update(n_found_in_gtf=n_found, n_gtf_genes=len(names))
    log.info(f"  Found in the GTF    : {n_found:,} of {len(genes):,} expressed genes")
    stranded = n.strand_aware
    before = {k: bp_total(v) for k, v in ({"all": regions} if isinstance(regions, Path) else regions).items()}
    regions = restrict_regions(regions, bed, work, stranded=stranded)
    after = {k: bp_total(v) for k, v in ({"all": regions} if isinstance(regions, Path) else regions).items()}
    info["region_bp"] = {k: {"before": before[k], "after": after[k]} for k in before}
    for k in before:
        frac = after[k] / before[k] if before[k] else 0.0
        log.info(f"    {k:<10}: {after[k] / 1e6:,.1f} of {before[k] / 1e6:,.1f} Mb kept ({100 * frac:.0f}%)")
        if after[k] == 0:
            log.warning(f"    WARNING: no {k} region left after the expression filter")
    info.update(positive_expression_qc(pos_annot, names))
    return regions, info
