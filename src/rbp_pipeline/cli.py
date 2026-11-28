"""
Command line.

    rbp-pipeline run config.yaml [--set model.max_len=100 ...]
    rbp-pipeline default-config > my_protein.yaml
    rbp-pipeline validate config.yaml
    rbp-pipeline make-regions --gtf gencode.gtf --out-dir ~/ref   # stranded UTR/exonic/intronic BEDs
    rbp-pipeline predict --model results/MY_PROTEIN --input new_peaks.bed --out scored/
    rbp-pipeline evaluate other_cell_line.yaml --model results/MY_PROTEIN
    rbp-pipeline compare results/PROTEIN_A results/PROTEIN_B --out results/compare
    rbp-pipeline demo --out demo/                                 # small synthetic dataset, no downloads

`run_rbp_analysis.py` (the original flag-based interface) still works via `legacy_main`.
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from . import PipelineError, __version__
from .config import Config, default_yaml, load_config, validate


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="rbp-pipeline", description="RBP binding-site analysis from eCLIP peaks")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the pipeline from a YAML config")
    run_p.add_argument("config", help="Path to YAML config")
    run_p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                       help="Override a config value, e.g. --set negatives.strategy=shuffle (repeatable)")

    val_p = sub.add_parser("validate", help="Check a config and its input files without running")
    val_p.add_argument("config")
    val_p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")

    sub.add_parser("default-config", help="Print a commented default config")

    reg_p = sub.add_parser("make-regions", help="Write stranded UTR / exonic / intronic BEDs from a GTF "
                                                "(for reference.genes_bed)")
    reg_p.add_argument("--gtf", required=True, help="GENCODE / Ensembl GTF")
    reg_p.add_argument("--out-dir", required=True, help="Folder for the BED files")

    pred_p = sub.add_parser("predict", help="Score the intervals of a BED with the models saved by a run")
    pred_p.add_argument("--model", required=True, help="Results folder of a run (contains model_card.json)")
    pred_p.add_argument("--input", required=True, help="BED of intervals to score")
    pred_p.add_argument("--out", required=True, help="Output folder (predictions.csv)")
    pred_p.add_argument("--genome", default=None, help="Genome FASTA (default: the one the models were trained with)")
    pred_p.add_argument("--window", default="model",
                        help="Resize intervals: 'model' (as in training, default), 'none' (as given) or a width in bp")

    ev_p = sub.add_parser("evaluate", help="Test saved models on another dataset described by a config, "
                                           "e.g. the same protein in another cell line (no retraining)")
    ev_p.add_argument("config", help="YAML config for the new dataset (its own name, input, references)")
    ev_p.add_argument("--model", required=True, help="Results folder of the run whose models to test")
    ev_p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")

    cmp_p = sub.add_parser("compare", help="Compare several runs (and evaluations) side by side")
    cmp_p.add_argument("runs", nargs="+", help="Results folders of runs or evaluations")
    cmp_p.add_argument("--out", required=True, help="Output folder (compare_report.html, compare_metrics.csv)")

    demo_p = sub.add_parser("demo", help="Write a small synthetic dataset (genome, GTF, peaks, configs)")
    demo_p.add_argument("--out", required=True, help="Folder to create")

    args = p.parse_args(argv)
    try:
        if args.command == "default-config":
            sys.stdout.write(default_yaml())
            return 0
        if args.command == "make-regions":
            return make_regions(args.gtf, args.out_dir)
        if args.command == "demo":
            from .demo import make_demo
            paths = make_demo(args.out)
            print(f"Demo dataset written to {args.out}\n  configs: {paths['configs']}\n"
                  f"  try:    cd {args.out} && rbp-pipeline run configs/RBP_A_CELL1.yaml")
            return 0
        if args.command == "compare":
            from .compare import compare_runs
            _plain_logging()
            compare_runs([__import__("pathlib").Path(r) for r in args.runs], __import__("pathlib").Path(args.out))
            return 0
        if args.command == "predict":
            return predict(args.model, args.input, args.out, args.genome, args.window)
        cfg = load_config(args.config, args.overrides)
        if args.command == "validate":
            validate(cfg)
            print(f"OK: {args.config} is valid (results would go to {cfg.out_dir})")
            return 0
        if args.command == "evaluate":
            from .pipeline import evaluate
            evaluate(cfg, args.model)
            return 0
        from .pipeline import run   # heavy imports (torch) only when actually running
        run(cfg)
        return 0
    except PipelineError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


def _plain_logging() -> None:
    import logging
    logging.getLogger("rbp_pipeline").handlers.clear()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("rbp_pipeline").propagate = True
    logging.getLogger("rbp_pipeline").setLevel(logging.INFO)


def predict(model: str, input_bed: str, out: str, genome: Optional[str], window: str) -> int:
    import logging
    from pathlib import Path
    from .inference import predict_bed

    _plain_logging()
    if str(window).lower() in ("none", "null"):
        win = None
    elif window == "model":
        win = "model"
    else:
        try:
            win = int(window)
        except ValueError:
            raise PipelineError(f"--window must be 'model', 'none' or a whole number, got '{window}'")
    predict_bed(Path(model), Path(input_bed), Path(out), Path(genome) if genome else None, win)
    return 0


def make_regions(gtf: str, out_dir: str) -> int:
    import logging
    from pathlib import Path
    from .annotation import REGION_CLASSES, region_beds_from_gtf

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    gtf_path, out = Path(gtf).expanduser(), Path(out_dir).expanduser()
    if not gtf_path.is_file():
        raise PipelineError(f"GTF not found: {gtf_path}")
    out.mkdir(parents=True, exist_ok=True)
    beds = region_beds_from_gtf(gtf_path, out / "_cache")
    stem = gtf_path.name.removesuffix(".gz").removesuffix(".gtf")
    written = {}
    for cls in REGION_CLASSES:
        dst = out / f"{stem}.{cls}.stranded.bed"
        dst.write_text(beds[cls].read_text())
        written[cls] = dst
    genic = out / f"{stem}.genic.stranded.bed"
    genic.write_text("".join(written[c].read_text() for c in REGION_CLASSES))
    for cls, path in {**written, "all genic": genic}.items():
        n = sum(1 for _ in open(path))
        print(f"  {cls:<10} {n:>9,} regions  {path}")
    print("\nUse one as reference.genes_bed (e.g. the exonic + UTR file for an mRNA-binding protein), "
          "or set negatives.source: gtf to build them on the fly.")
    return 0


# ─────────────────────────────────────────────────────────────────────────────
# Backward-compatible flag interface (run_rbp_analysis.py)
# ─────────────────────────────────────────────────────────────────────────────

def legacy_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generalised RBP analysis pipeline (flag interface; "
                                            "prefer `rbp-pipeline run config.yaml`)")
    p.add_argument("--input", required=True, help="Path to eCLIP BED file")
    p.add_argument("--name", required=True, help="Protein name (output folder/filenames)")
    p.add_argument("--genome", required=True, help="GRCh38 genome FASTA (chr-prefixed names)")
    p.add_argument("--gtf", default=None, help="(Optional) GENCODE GTF for region annotation")
    p.add_argument("--genes-bed", default=None, help="Regions negatives are drawn from (required unless --negatives)")
    p.add_argument("--output-dir", default="./results")
    p.add_argument("--negatives", default=None, help="Pre-computed negatives BED (skips generation)")
    p.add_argument("--negative-strategy", choices=["gc-matched", "shuffle"], default="gc-matched")
    p.add_argument("--gc-candidates", type=int, default=10)
    p.add_argument("--window", type=int, default=None)
    p.add_argument("--test-chroms", nargs="+", default=["chr21", "chr22", "chrX"])
    p.add_argument("--val-chroms", nargs="+", default=["chr19", "chr20"])
    p.add_argument("--min-log2fc", type=float, default=None)
    p.add_argument("--min-log10p", type=float, default=None)
    p.add_argument("--max-len", type=int, default=126)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-annotation", action="store_true")
    p.add_argument("--skip-report", action="store_true")
    return p


def config_from_legacy_args(args: argparse.Namespace) -> Config:
    cfg = Config(name=args.name, input=args.input, output_dir=args.output_dir, seed=args.seed)
    cfg.reference.genome, cfg.reference.genes_bed, cfg.reference.gtf = args.genome, args.genes_bed, args.gtf
    cfg.peaks.min_log2fc, cfg.peaks.min_log10p, cfg.peaks.window = args.min_log2fc, args.min_log10p, args.window
    cfg.negatives.strategy, cfg.negatives.gc_candidates = args.negative_strategy, args.gc_candidates
    cfg.negatives.bed = args.negatives
    cfg.split.test_chroms, cfg.split.val_chroms = list(args.test_chroms), list(args.val_chroms)
    cfg.model.max_len = args.max_len
    cfg.steps.annotation = not args.skip_annotation
    cfg.steps.report = not args.skip_report
    return cfg


def legacy_main(argv: Optional[List[str]] = None):
    """Parse the original flags, run, and return the results dict (exits 1 on PipelineError)."""
    cfg = config_from_legacy_args(legacy_parser().parse_args(argv))
    from .pipeline import run
    try:
        return run(cfg)
    except PipelineError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
