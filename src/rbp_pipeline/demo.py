"""
A small synthetic dataset that runs end to end in a few minutes on a laptop, with no downloads:
a 9-chromosome genome with stranded genes (UTRs, exons, introns), a matching GTF, and eCLIP-style
peak files for two made-up RNA-binding proteins with different planted motifs, one of them in two
"cell lines". Configs for `rbp-pipeline run`, an evaluation sheet for the Nextflow workflow, and a
gene list for expression matching are written alongside.

    rbp-pipeline demo --out demo/
    rbp-pipeline run demo/configs/RBP_A_CELL1.yaml
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

CHROMS = ["chr1", "chr2", "chr3", "chr4", "chr19", "chr20", "chr21", "chr22", "chrX"]
CHROM_LEN = 60_000
# DNA, planted twice per peak (18-26 nt apart) on the RNA (peak) strand. Short motifs with random spacing keep
# exact shared 20-mers between peaks rare, as in real data, so the leakage check stays quiet.
MOTIFS = {"RBP_A": "TGCATG", "RBP_B": "AGGACT"}
# (name, protein, seed, grid offset): RBP_B sits between RBP_A's slots so their planted sites never overlap
DATASETS = [("RBP_A_CELL1", "RBP_A", 1, 0), ("RBP_A_CELL2", "RBP_A", 2, 0), ("RBP_B_CELL1", "RBP_B", 3, 110)]
UNEXPRESSED_SUFFIX = "_4"      # the 4th gene on every chromosome is "not expressed": no peaks, no negatives
_COMP = str.maketrans("ACGT", "TGCA")


def _revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


def _genes(rng: random.Random) -> List[Tuple[str, int, int, str, str, List[Tuple[str, int, int]]]]:
    """(chrom, start, end, strand, name, [(feature, start, end)]) with 0-based half-open coordinates."""
    genes = []
    for c in CHROMS:
        for k in range(4):
            start = 1_000 + k * 14_500
            end = start + 12_000
            strand = "+" if (k + CHROMS.index(c)) % 2 == 0 else "-"
            name = f"GENE_{c[3:]}_{k + 1}"
            # transcript order 5'UTR, exon 1, intron, exon 2, 3'UTR (mirrored on '-')
            parts = [("five_prime_utr", 0, 600), ("CDS", 600, 2_400), ("intron", 2_400, 7_000),
                     ("CDS", 7_000, 10_200), ("three_prime_utr", 10_200, 12_000)]
            feats = []
            for f, a, b in parts:
                if strand == "+":
                    feats.append((f, start + a, start + b))
                else:
                    feats.append((f, end - b, end - a))
            genes.append((c, start, end, strand, name, feats))
    return genes


def _gtf(genes) -> str:
    lines = []
    for c, s, e, strand, name, feats in genes:
        attrs = f'gene_id "{name}.1"; gene_name "{name}"; gene_type "protein_coding";'
        lines.append(f"{c}\tdemo\tgene\t{s + 1}\t{e}\t.\t{strand}\t.\t{attrs}\n")
        for f, a, b in feats:
            if f == "intron":
                continue
            lines.append(f"{c}\tdemo\texon\t{a + 1}\t{b}\t.\t{strand}\t.\t{attrs}\n")
            lines.append(f"{c}\tdemo\t{'UTR' if 'utr' in f else 'CDS'}\t{a + 1}\t{b}\t.\t{strand}\t.\t{attrs}\n")
    return "".join(lines)


def _peaks(genes, genome: Dict[str, List[str]], motif: str, seed: int, offset: int = 0,
           n_per_gene: int = 20) -> List[str]:
    """Peaks in exons/UTRs (some intronic), each carrying the motif on the gene's strand."""
    rng = random.Random(seed)
    rows = []
    for c, s, e, strand, name, feats in genes:
        if name.endswith(UNEXPRESSED_SUFFIX):
            continue
        slots = list(range(s + 100 + offset, e - 200, 220))
        rng.shuffle(slots)
        used = 0
        for start in slots:
            if used == n_per_gene:
                break
            feat = next(f for f, a, b in feats if a <= start < b)
            if feat == "intron" and rng.random() < 0.8:      # mostly exonic / UTR binding
                continue
            plen = rng.randint(60, 90)
            gap = rng.randint(18, 26)
            first = start + (plen - gap - len(motif)) // 2 + rng.randint(-5, 5)
            site = _revcomp(motif) if strand == "-" else motif
            for pos in (first, first + gap):
                genome[c][pos:pos + len(site)] = list(site)
            score = round(rng.uniform(3.2, 8.0), 2)
            rows.append(f"{c}\t{start}\t{start + plen}\t{name}_{len(rows)}\t1000\t{strand}\t{score}\t"
                        f"{round(rng.uniform(3.5, 20), 2)}\t-1\t-1\n")
            used += 1
    return rows


def _config(name: str, peaks: str) -> Dict:
    return {
        "name": name, "input": f"../{peaks}", "output_dir": "results", "seed": 42,
        "reference": {"genome": "../reference/demo_genome.fa", "genes_bed": None,
                      "gtf": "../reference/demo.gtf", "assembly": "any"},
        "peaks": {"min_log2fc": 3, "min_log10p": 3, "window": None},
        "negatives": {"strategy": "gc-matched", "gc_candidates": 20, "source": "gtf",
                      "region_classes": ["UTR", "exonic", "intronic"], "match_region": True,
                      "expressed_genes": "../reference/expressed_genes.txt"},
        "evaluation": {"n_seeds": 1, "bootstrap": 200, "bootstrap_unit": "pair"},   # few genes in a toy genome
        "model": {"epochs": 12, "lr_kmers": [3, 4, 5]},
        "interpretation": {"n_sequences": 100, "motifs": True, "enrichment": False},
        "steps": {"report": False, "html_report": True},
    }


def make_demo(out: Path, seed: int = 0) -> Dict[str, Path]:
    """Write the demo dataset to `out`; returns the paths of its configs and sheets."""
    out = Path(out).expanduser()
    (out / "reference").mkdir(parents=True, exist_ok=True)
    (out / "configs").mkdir(exist_ok=True)
    rng = random.Random(seed)
    genome = {c: [rng.choice("ACGT") for _ in range(CHROM_LEN)] for c in CHROMS}
    genes = _genes(rng)

    written: Dict[str, Path] = {}
    for name, rbp, s, offset in DATASETS:
        rows = _peaks(genes, genome, MOTIFS[rbp], seed + 100 * s, offset)
        path = out / f"{name}_peaks.bed"
        path.write_text("".join(rows))
        written[name] = path

    with open(out / "reference" / "demo_genome.fa", "w") as f:
        for c in CHROMS:
            seq = "".join(genome[c])
            f.write(f">{c}\n" + "\n".join(seq[i:i + 60] for i in range(0, len(seq), 60)) + "\n")
    (out / "reference" / "demo.gtf").write_text(_gtf(genes))
    # all genes "expressed" except one per chromosome, so expression matching has something to do
    expressed = [g[4] for g in genes if not g[4].endswith(UNEXPRESSED_SUFFIX)]
    (out / "reference" / "expressed_genes.txt").write_text("\n".join(expressed) + "\n")

    configs = []
    for name, _, _, _ in DATASETS:
        cpath = out / "configs" / f"{name}.yaml"
        cpath.write_text(yaml.safe_dump(_config(name, f"{name}_peaks.bed"), sort_keys=False))
        configs.append(cpath)
    # Nextflow sheets: which configs to train on, and which trained models to test on which dataset
    (out / "runs.csv").write_text("config\n" + "".join(f"configs/{c.name}\n" for c in configs
                                                     if "CELL2" not in c.name))
    (out / "evaluate.csv").write_text("config,model\nconfigs/RBP_A_CELL2.yaml,RBP_A_CELL1\n")
    (out / "README.txt").write_text(
        "Synthetic demo for rbp-pipeline (no real biology).\n\n"
        "RBP_A binds UGCAUG, RBP_B binds AGGACU (two copies per site); RBP_A has a second 'cell line' dataset.\n\n"
        "One run:\n  rbp-pipeline run configs/RBP_A_CELL1.yaml\n\n"
        "Test the RBP_A models on the second cell line:\n"
        "  rbp-pipeline evaluate configs/RBP_A_CELL2.yaml --model results/RBP_A_CELL1\n\n"
        "Compare runs:\n  rbp-pipeline compare results/RBP_A_CELL1 results/RBP_B_CELL1 --out results/compare\n\n"
        "Everything at once with Nextflow (from this folder):\n"
        "  nextflow run <path or GitHub name of rbp-analysis-pipeline> --runs runs.csv --evaluate evaluate.csv\n")
    return {"configs": out / "configs", "runs": out / "runs.csv", "evaluate": out / "evaluate.csv"}
