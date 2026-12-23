"""Gzipped inputs: ENCODE peak BEDs and GENCODE annotation ship compressed, so every
user-supplied input must read the same way plain or gzipped."""
import gzip

import pytest

from rbp_pipeline.expression import bp_total
from rbp_pipeline.io_utils import is_gzipped, open_text
from rbp_pipeline.negative_sampling import _data_lines
from rbp_pipeline.preprocessing import read_bed, validate_bed

LINES = "chr1\t100\t200\ta\t0\t+\nchr2\t300\t400\tb\t0\t-\n"


def plain(tmp_path, text=LINES, name="in.bed"):
    p = tmp_path / name
    p.write_text(text)
    return p


def gzipped(tmp_path, text=LINES, name="in.bed.gz"):
    p = tmp_path / name
    p.write_bytes(gzip.compress(text.encode()))
    return p


def test_is_gzipped_detects_by_content_not_name(tmp_path):
    assert not is_gzipped(plain(tmp_path))
    assert is_gzipped(gzipped(tmp_path))
    # compressed but saved without the .gz suffix, and vice versa
    assert is_gzipped(gzipped(tmp_path, name="mislabelled.bed"))
    assert not is_gzipped(plain(tmp_path, name="mislabelled.bed.gz"))


def test_is_gzipped_on_missing_file_is_false(tmp_path):
    assert not is_gzipped(tmp_path / "absent.bed")


@pytest.mark.parametrize("make", [plain, gzipped])
def test_open_text_round_trip(tmp_path, make):
    with open_text(make(tmp_path)) as f:
        assert f.read() == LINES


def test_open_text_missing_file_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        open_text(tmp_path / "absent.bed")


def test_validate_bed_accepts_gzipped_peaks(tmp_path):
    out_plain = tmp_path / "p"
    out_gz = tmp_path / "g"
    out_plain.mkdir()
    out_gz.mkdir()
    a = validate_bed(plain(tmp_path), out_plain)
    b = validate_bed(gzipped(tmp_path), out_gz)
    assert list(a["chrom"]) == list(b["chrom"]) == ["chr1", "chr2"]
    assert list(a["start"]) == list(b["start"])
    assert list(a["strand"]) == list(b["strand"])


def test_read_bed_accepts_gzipped(tmp_path):
    a = read_bed(plain(tmp_path), "neg")
    b = read_bed(gzipped(tmp_path), "neg")
    assert list(a["chrom"]) == list(b["chrom"])
    assert len(b) == 2


def test_exclusion_input_accepts_gzipped(tmp_path):
    """negatives.exclude takes ENCODE replicate peak files, which are always .bed.gz."""
    assert list(_data_lines(gzipped(tmp_path))) == LINES.splitlines(keepends=True)


def test_bp_total_accepts_gzipped(tmp_path):
    assert bp_total(gzipped(tmp_path)) == bp_total(plain(tmp_path)) == 200


def test_gzipped_bed_with_header_and_comments(tmp_path):
    text = "track name=peaks\n# a comment\n" + LINES
    assert len(read_bed(gzipped(tmp_path, text), "neg")) == 2


def test_gzipped_gtf_gives_the_same_annotation(tmp_path, synthetic_dataset):
    """GENCODE annotation is distributed as .gtf.gz."""
    from rbp_pipeline.annotation import feature_bed_from_gtf

    gtf = synthetic_dataset["gtf"]
    gz = tmp_path / "mini.gtf.gz"
    gz.write_bytes(gzip.compress(gtf.read_bytes()))
    cache_a, cache_b = tmp_path / "ca", tmp_path / "cb"
    a = feature_bed_from_gtf(gtf, cache_a).read_text()
    b = feature_bed_from_gtf(gz, cache_b).read_text()
    assert a == b and a.strip()


def test_gzipped_gtf_gene_index_matches(tmp_path, synthetic_dataset):
    from rbp_pipeline.expression import gene_index

    gtf = synthetic_dataset["gtf"]
    gz = tmp_path / "mini.gtf.gz"
    gz.write_bytes(gzip.compress(gtf.read_bytes()))
    a = gene_index(gtf, tmp_path / "ca").read_text()
    b = gene_index(gz, tmp_path / "cb").read_text()
    assert a == b and a.strip()


def test_gzipped_genome_fasta_falls_back_to_in_memory_reading(tmp_path, synthetic_dataset):
    """A plain-gzip FASTA cannot be indexed by samtools faidx (that needs bgzip), so the
    in-memory reader must handle it rather than the run dying on a decode error."""
    import pandas as pd

    from rbp_pipeline.genome import Genome

    fa = synthetic_dataset["genome"]
    gz = tmp_path / "genome.fa.gz"
    gz.write_bytes(gzip.compress(fa.read_bytes()))
    regions = pd.DataFrame([{"chrom": "chr21", "start": 100, "end": 140}])
    plain_seqs = Genome(fa).fetch(regions, tmp_path)
    gz_seqs = Genome(gz).fetch(regions, tmp_path)
    assert gz_seqs == plain_seqs
    assert len(next(iter(gz_seqs.values()))) == 40
    assert Genome(gz).chrom_names() == Genome(fa).chrom_names()
