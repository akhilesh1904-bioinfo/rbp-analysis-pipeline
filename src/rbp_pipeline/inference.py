"""
Saved models: write them after a run, load them later, and score new peaks.

A run writes, next to its results:
  <name>_cnn.pt            CNN weights (first seed)
  <name>_lr.joblib         k-mer logistic regression + its vectorizer
  <name>_composition.joblib dinucleotide-composition baseline
  model_card.json          everything needed to reuse them: sequence length, k-mers, window,
                           genome, and which chromosomes were used for training/validation/test
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import pandas as pd

from . import PipelineError, __version__
from .config import Config

log = logging.getLogger("rbp_pipeline")

MODEL_CARD = "model_card.json"


def save_models(results: Dict[str, Any], cfg: Config, chroms_by_split: Dict[str, Sequence[str]],
                out_dir: Path) -> Path:
    """Write the trained models and model_card.json to `out_dir`; returns the card path."""
    import joblib
    import torch

    files = {"cnn": f"{cfg.name}_cnn.pt", "lr": f"{cfg.name}_lr.joblib",
             "composition": f"{cfg.name}_composition.joblib"}
    torch.save(results["cnn_model"].state_dict(), out_dir / files["cnn"])
    joblib.dump({"clf": results["lr_clf"], "vectorizer": results["lr_vec"],
                 "ks": list(getattr(results["lr_vec"], "rbp_ks", cfg.model.lr_kmers))}, out_dir / files["lr"])
    if results.get("composition_model") is not None:
        joblib.dump(results["composition_model"], out_dir / files["composition"])
    else:
        files.pop("composition")

    m = results.get("metrics", {})
    card = {
        "rbp_pipeline_version": __version__,
        "name": cfg.name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": files,
        "model": {"max_len": cfg.model.max_len, "dropout": cfg.model.dropout, "lr_kmers": list(cfg.model.lr_kmers)},
        "seed": (results.get("seeds") or [cfg.seed])[0],
        "input": cfg.input,
        "peaks": {"window": cfg.peaks.window, "min_log2fc": cfg.peaks.min_log2fc, "min_log10p": cfg.peaks.min_log10p},
        "reference": {"genome": cfg.reference.genome, "assembly": cfg.reference.assembly, "gtf": cfg.reference.gtf},
        "split": {"test_chroms": list(cfg.split.test_chroms), "val_chroms": list(cfg.split.val_chroms),
                  "train_chroms": sorted(chroms_by_split.get("train", []))},
        "negatives": {k: v for k, v in vars(cfg.negatives).items()},
        "test_roc_auc": {k: m[k]["roc_auc"] for k in ("cnn", "lr", "ensemble", "gc_baseline", "dinuc_baseline")
                         if k in m},
    }
    path = out_dir / MODEL_CARD
    path.write_text(json.dumps(card, indent=2, default=str))
    log.info(f"  Models saved        : {', '.join(files.values())} + {MODEL_CARD}")
    return path


def load_models(model_dir: Path) -> Dict[str, Any]:
    """Load the models a run saved. `model_dir` is the run's results folder (with model_card.json)."""
    import joblib
    import torch
    from .models import DEVICE, RBP_CNN

    model_dir = Path(model_dir).expanduser()
    card_path = model_dir / MODEL_CARD
    if not card_path.is_file():
        raise PipelineError(f"No {MODEL_CARD} in {model_dir}. Point --model at the results folder of a run made "
                            "with rbp-pipeline v0.8.0 or later.")
    card = json.loads(card_path.read_text())
    files = card["files"]
    cnn = RBP_CNN(dropout=card["model"]["dropout"]).to(DEVICE)
    cnn.load_state_dict(torch.load(model_dir / files["cnn"], map_location=DEVICE))
    cnn.eval()
    lr = joblib.load(model_dir / files["lr"])
    comp = joblib.load(model_dir / files["composition"]) if "composition" in files else None
    return {"card": card, "cnn": cnn, "lr_clf": lr["clf"], "lr_vec": lr["vectorizer"], "composition": comp,
            "dir": model_dir}


def score_sequences(models: Dict[str, Any], seqs: Sequence[str]) -> Dict[str, list]:
    from .models import cnn_predict, lr_predict
    cnn = cnn_predict(models["cnn"], seqs, models["card"]["model"]["max_len"])
    lr = lr_predict(models["lr_clf"], models["lr_vec"], seqs)
    return {"cnn": cnn, "lr": lr, "ensemble": [(a + b) / 2 for a, b in zip(cnn, lr)]}


def predict_bed(model_dir: Path, input_bed: Path, out_dir: Path, genome: Optional[Path] = None,
                window: Any = "model") -> Path:
    """
    Score every interval of a BED with saved models (no labels, no negatives). Sequences are read
    on each interval's strand and resized like the training peaks unless `window` says otherwise
    ("model" = as in training, None = as given, or a width in bp). Writes predictions.csv with a
    column saying whether each interval lies on a chromosome the models were trained or tuned on.
    """
    from .genome import Genome, check_peaks_within_genome
    from .preprocessing import validate_bed
    from .sequence_extraction import attach_sequences

    models = load_models(model_dir)
    card = models["card"]
    genome_path = Path(genome or card["reference"]["genome"]).expanduser()
    if not genome_path.is_file():
        raise PipelineError(f"Genome FASTA not found: {genome_path} (pass --genome)")
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    win = card["peaks"]["window"] if window == "model" else window

    log.info(f"Scoring {input_bed} with the {card['name']} models from {models['dir']}")
    df = validate_bed(Path(input_bed).expanduser(), out_dir, window=win)
    g = Genome(genome_path)
    df = check_peaks_within_genome(df, g)
    fetched = g.fetch(df[["chrom", "start", "end"]], out_dir)
    df = attach_sequences(df, fetched, "peak_id", out_dir / "scored.fa")
    if not len(df):
        raise PipelineError("No sequences could be extracted — check that the genome matches the BED.")

    scores = score_sequences(models, df["sequence"].tolist())
    seen = set(card["split"]["train_chroms"]) | set(card["split"]["val_chroms"])
    out = df.drop(columns=[c for c in ("log2fc", "log10p") if df[c].isna().all()] if len(df) else [])
    out = out.assign(cnn_prob=scores["cnn"], lr_prob=scores["lr"], mean_prob=scores["ensemble"],
                     model_saw_chromosome=out["chrom"].isin(seen))
    cols = ["peak_id", "chrom", "start", "end", "strand", "name", "model_saw_chromosome", "cnn_prob", "lr_prob",
            "mean_prob"]
    out = out[[c for c in cols if c in out] + [c for c in out.columns if c not in cols and c != "sequence"]
              + ["sequence"]].sort_values("mean_prob", ascending=False)
    path = out_dir / "predictions.csv"
    out.to_csv(path, index=False)
    n_seen = int(out["model_saw_chromosome"].sum())
    log.info(f"  Scored              : {len(out):,} intervals -> {path}")
    if n_seen:
        log.info(f"  Note: {n_seen:,} intervals lie on chromosomes used for training or validation; only "
                 f"{card['split']['test_chroms']} were held out, so treat those scores as optimistic.")
    return path
