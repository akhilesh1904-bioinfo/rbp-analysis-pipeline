"""Expression-matched negatives: reading gene lists / TPM tables and clipping regions to expressed genes."""
import pandas as pd
import pytest

from conftest import needs_tools
from rbp_pipeline import PipelineError
from rbp_pipeline.expression import (expressed_gene_bed, gene_key, positive_expression_qc, read_expressed_genes,
                                     restrict_regions)


def test_gene_key_strips_ensembl_versions_only():
    assert gene_key("ENSG00000141510.18") == "ENSG00000141510"
    assert gene_key("ENSG00000182378.15_PAR_Y") == "ENSG00000182378"
    assert gene_key(" TP53 ") == "TP53"


def test_gene_list(tmp_path):
    f = tmp_path / "genes.txt"
    f.write_text("gene\nTP53\n# comment\nENSG00000000003.15\n\nMYC\n")
    genes, info = read_expressed_genes(str(f))
    assert genes == {"TP53", "ENSG00000000003", "MYC"} and info["kind"] == "list"


def test_tpm_tables_are_averaged(tmp_path):
    a, b = tmp_path / "rep1.tsv", tmp_path / "rep2.tsv"
    a.write_text("gene_id\ttranscript_id(s)\tTPM\tFPKM\nENSG1.1\tx\t4.0\t1\nENSG2.3\tx\t0.4\t1\nENSG3.1\tx\t1.5\t1\n")
    b.write_text("gene_id\ttranscript_id(s)\tTPM\tFPKM\nENSG1.1\tx\t2.0\t1\nENSG2.3\tx\t0.2\t1\n")
    genes, info = read_expressed_genes([str(a), str(b)], min_tpm=1.0)
    # ENSG3 is missing from rep2 (counts as 0): mean 0.75 < 1
    assert genes == {"ENSG1"} and info["kind"] == "table" and info["n_genes_in_table"] == 3
    genes, _ = read_expressed_genes([str(a)], min_tpm=1.0)
    assert genes == {"ENSG1", "ENSG3"}


def test_csv_table_with_symbol_column_and_custom_tpm(tmp_path):
    f = tmp_path / "expr.csv"
    f.write_text("gene_name,tpm_mean\nTP53,10\nMYC,0.1\n")
    genes, _ = read_expressed_genes(str(f), min_tpm=1, tpm_column="tpm_mean")
    assert genes == {"TP53"}


def test_mixing_lists_and_tables_refused(tmp_path):
    a, b = tmp_path / "a.tsv", tmp_path / "b.txt"
    a.write_text("gene_id\tTPM\nX\t1\n")
    b.write_text("X\n")
    with pytest.raises(PipelineError, match="mixes"):
        read_expressed_genes([str(a), str(b)])


def _gtf(tmp_path):
    gtf = tmp_path / "g.gtf"
    gtf.write_text(
        'chr1\ts\tgene\t1\t1000\t.\t+\t.\tgene_id "ENSG1.2"; gene_name "AAA";\n'
        'chr1\ts\tgene\t2001\t3000\t.\t-\t.\tgene_id "ENSG2.1"; gene_name "BBB";\n'
        'chr1\ts\tgene\t5001\t6000\t.\t+\t.\tgene_id "ENSG3.1"; gene_name "CCC";\n')
    return gtf


def test_expressed_gene_bed_matches_ids_or_names(tmp_path):
    bed, names, found = expressed_gene_bed(_gtf(tmp_path), {"ENSG1", "CCC", "NOPE"}, tmp_path / "e.bed",
                                           tmp_path / "cache")
    assert names == {"AAA", "CCC"} and found == 2
    assert bed.read_text().splitlines()[0].split("\t") == ["chr1", "0", "1000", "AAA", "0", "+"]
    with pytest.raises(PipelineError, match="None of the genes"):
        expressed_gene_bed(_gtf(tmp_path), {"NOPE"}, tmp_path / "e2.bed", tmp_path / "cache")


@needs_tools
def test_restrict_regions_clips_to_expressed_genes_on_the_same_strand(tmp_path):
    regions = tmp_path / "r.bed"
    regions.write_text("chr1\t0\t10000\tg\t0\t+\nchr1\t0\t10000\tg\t0\t-\n")
    bed, _, _ = expressed_gene_bed(_gtf(tmp_path), {"AAA", "BBB"}, tmp_path / "e.bed", tmp_path / "cache")
    out = restrict_regions({"exonic": regions}, bed, tmp_path / "work")
    rows = [l.split("\t") for l in out["exonic"].read_text().splitlines()]
    assert [(r[1], r[2], r[5]) for r in rows] == [("0", "1000", "+"), ("2000", "3000", "-")]
    single = restrict_regions(regions, bed, tmp_path / "work2")
    assert len(single.read_text().splitlines()) == 2


def test_positive_expression_qc():
    annot = pd.DataFrame({"gene_name": ["AAA", "AAA", "BBB", None, "."]})
    qc = positive_expression_qc(annot, {"AAA"})
    assert qc["n_genic_positives"] == 3 and qc["positives_in_expressed_genes"] == pytest.approx(2 / 3)
