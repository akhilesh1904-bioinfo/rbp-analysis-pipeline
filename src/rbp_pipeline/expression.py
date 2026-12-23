"""
Expression-matched negatives: restrict the regions negatives are drawn from to genes expressed
in the cell line, so a negative is not "unbound" merely because its gene is silent.

Accepts a plain gene list (one symbol or Ensembl ID per line) or expression tables with a TPM
column (e.g. ENCODE RSEM gene quantifications). Several tables are averaged per gene.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import pandas as pd

from . import PipelineError
from .annotation import atomic_write_text
from .genome import VALID_CHROMS
from .io_utils import open_text

log = logging.getLogger("rbp_pipeline")

_ENSG = re.compile(r"^(ENS[A-Z]*G\d+)")
_GENE_ID = re.compile(r'gene_id "([^"]+)"')
_GENE_NAME = re.compile(r'gene_name "([^"]+)"')
GENE_COLUMNS = ("gene_id", "gene_name", "gene", "gene_symbol", "symbol", "Gene", "Gene name", "Gene ID")


def gene_key(name: str) -> str:
    """Ensembl IDs lose their version ('ENSG00000141510.18' -> 'ENSG00000141510'); symbols are kept."""
    name = str(name).strip()
    m = _ENSG.match(name)
    return m.group(1) if m else name


def _first_line(path: Path) -> str:
    with open_text(path) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                return line.rstrip("\n")
    return ""


def _is_table(path: Path, tpm_column: str) -> bool:
    header = re.split(r"[\t,]", _first_line(path))
    return tpm_column.lower() in (h.strip().lower() for h in header)


def read_expressed_genes(paths: Union[str, Sequence[str]], min_tpm: float = 1.0,
                         tpm_column: str = "TPM") -> Tuple[Set[str], Dict[str, Any]]:
    """
    Return (expressed gene keys, info). A file whose header has `tpm_column` is read as a table
    (genes with mean TPM >= min_tpm across all tables are kept); any other file is a gene list.
    Mixing tables and lists is refused.
    """
    files = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    kinds = {f: _is_table(f, tpm_column) for f in files}
    if len(set(kinds.values())) > 1:
        raise PipelineError("negatives.expressed_genes mixes expression tables and gene lists; use one kind")

    if not any(kinds.values()):
        genes: Set[str] = set()
        for f in files:
            with open_text(f) as fh:
                for line in fh:
                    tok = line.strip().split("\t")[0].split(",")[0].strip()
                    if tok and not tok.startswith("#") and tok.lower() not in ("gene", "gene_id", "gene_name", "symbol"):
                        genes.add(gene_key(tok))
        info = {"kind": "list", "files": [str(f) for f in files], "n_expressed": len(genes)}
        log.info(f"  Expressed genes     : {len(genes):,} from gene list")
        return genes, info

    tables = []
    for f in files:
        df = pd.read_csv(f, sep=None, engine="python", comment="#")
        tpm = next(c for c in df.columns if c.strip().lower() == tpm_column.lower())
        gcol = next((c for c in GENE_COLUMNS if c in df.columns), df.columns[0])
        t = pd.DataFrame({"gene": df[gcol].map(gene_key), "tpm": pd.to_numeric(df[tpm], errors="coerce")})
        tables.append(t.groupby("gene")["tpm"].sum())        # sum over PAR copies / duplicate IDs
    mean_tpm = pd.concat(tables, axis=1).fillna(0).mean(axis=1)
    genes = set(mean_tpm.index[mean_tpm >= min_tpm])
    info = {"kind": "table", "files": [str(f) for f in files], "min_tpm": min_tpm, "tpm_column": tpm_column,
            "n_genes_in_table": int(len(mean_tpm)), "n_expressed": len(genes)}
    log.info(f"  Expressed genes     : {len(genes):,} of {len(mean_tpm):,} with mean TPM >= {min_tpm:g}"
             f" ({len(files)} table{'s' if len(files) > 1 else ''})")
    return genes, info


def gene_index(gtf: Path, cache_dir: Path) -> Path:
    """Cached TSV of GTF genes: chrom start end strand gene_id(unversioned) gene_name."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{Path(gtf).name}.genes.v1.tsv"
    if cached.exists() and cached.stat().st_mtime >= Path(gtf).stat().st_mtime:
        return cached
    log.info("  Building GTF gene index (one-off)...")
    rows = []
    with open_text(gtf) as f:
        for line in f:
            if line.startswith("#"):
                continue
            c = line.split("\t", 8)
            if len(c) < 9 or c[2] != "gene" or c[0] not in VALID_CHROMS or c[6] not in ("+", "-"):
                continue
            gid = _GENE_ID.search(c[8])
            gname = _GENE_NAME.search(c[8])
            rows.append(f"{c[0]}\t{int(c[3]) - 1}\t{c[4]}\t{c[6]}\t{gene_key(gid.group(1)) if gid else '.'}\t"
                        f"{gname.group(1) if gname else '.'}\n")
    atomic_write_text(cached, "".join(rows))
    return cached


def expressed_gene_bed(gtf: Path, genes: Set[str], out_bed: Path, cache_dir: Path) -> Tuple[Path, Set[str], int]:
    """
    Stranded gene-body BED of GTF genes whose ID or name is in `genes`.
    Returns (bed, names of the matched genes, number of requested keys found in the GTF).
    """
    rows, names, found = [], set(), set()
    with open(gene_index(gtf, cache_dir)) as f:
        for line in f:
            chrom, start, end, strand, gid, gname = line.rstrip("\n").split("\t")
            hit = {gid, gname} & genes
            if not hit:
                continue
            found |= hit
            name = gname if gname != "." else gid
            names.add(name)
            rows.append(f"{chrom}\t{start}\t{end}\t{name}\t0\t{strand}\n")
    if not rows:
        raise PipelineError("None of the genes in negatives.expressed_genes were found in reference.gtf. "
                            "Check that the list uses gene symbols or Ensembl gene IDs from the same annotation.")
    out_bed.write_text(_sorted("".join(rows)))
    return out_bed, names, len(found)


def _sorted(text: str) -> str:
    return subprocess.run(["sort", "-k1,1", "-k2,2n"], input=text, capture_output=True, text=True, check=True,
                          env={**os.environ, "LC_ALL": "C"}).stdout


def _bedtools(args: List[str]) -> str:
    try:
        return subprocess.run(["bedtools"] + args, capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise PipelineError(f"bedtools {args[0]} failed:\n{e.stderr}") from e
    except FileNotFoundError as e:
        raise PipelineError("bedtools not found. Install with: conda install -c bioconda bedtools") from e


def restrict_regions(regions: Union[Path, Dict[str, Path]], expressed_bed: Path, work_dir: Path,
                     stranded: bool = True) -> Union[Path, Dict[str, Path]]:
    """
    Clip region BED(s) to expressed gene bodies (same strand when `stranded`). Overlapping genes
    are merged so no base is counted twice. Returns paths of the same shape as `regions`.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    single = isinstance(regions, (str, Path))
    items = {"all": Path(regions)} if single else {k: Path(v) for k, v in regions.items()}
    out: Dict[str, Path] = {}
    for cls, path in items.items():
        clipped = _bedtools(["intersect", "-a", str(path), "-b", str(expressed_bed)] + (["-s"] if stranded else []))
        text = _sorted("".join(_six_cols(clipped, cls)))
        if text and stranded:
            merged = subprocess.run(["bedtools", "merge", "-s", "-c", "6", "-o", "distinct", "-i", "stdin"],
                                    input=text, capture_output=True, text=True, check=True).stdout
            text = "".join(f"{c[0]}\t{c[1]}\t{c[2]}\t{cls}\t0\t{c[3]}\n"
                           for c in (l.split("\t") for l in merged.splitlines()) if len(c) >= 4)
        elif text:
            merged = subprocess.run(["bedtools", "merge", "-i", "stdin"], input=text, capture_output=True,
                                    text=True, check=True).stdout
            text = "".join(f"{l}\t{cls}\t0\t.\n" for l in merged.splitlines() if l.strip())
        dst = work_dir / f"expressed_regions.{cls}.bed"
        dst.write_text(text)
        out[cls] = dst
    return out["all"] if single else out


def _six_cols(text: str, label: str) -> Iterable[str]:
    for line in text.splitlines():
        c = line.split("\t")
        if len(c) < 3:
            continue
        strand = c[5] if len(c) > 5 and c[5] in ("+", "-") else "."
        yield f"{c[0]}\t{c[1]}\t{c[2]}\t{label}\t0\t{strand}\n"


def bp_total(path: Path) -> int:
    n = 0
    with open_text(path) as f:
        for line in f:
            c = line.split("\t", 3)
            if len(c) >= 3 and not line.startswith("#"):
                n += int(c[2]) - int(c[1])
    return n


def positive_expression_qc(pos_annot: Optional[pd.DataFrame], expressed_names: Set[str]) -> Dict[str, Any]:
    """Share of genic positives whose gene is in the expressed set (a check on the list and threshold)."""
    if pos_annot is None or "gene_name" not in pos_annot:
        return {}
    genic = pos_annot[pos_annot["gene_name"].notna() & ~pos_annot["gene_name"].astype(str).isin(["", ".", "nan"])]
    if not len(genic):
        return {}
    frac = float(genic["gene_name"].isin(expressed_names).mean())
    log.info(f"  Genic peaks in expressed genes: {100 * frac:.1f}%")
    if frac < 0.8:
        log.warning("    WARNING: fewer than 80% of genic peaks fall in genes called expressed. The expression "
                    "data may be from another cell line, or negatives.min_tpm may be too strict.")
    return {"positives_in_expressed_genes": frac, "n_genic_positives": int(len(genic))}
