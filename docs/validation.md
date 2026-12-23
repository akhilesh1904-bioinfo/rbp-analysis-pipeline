# Validation on real eCLIP data

The pipeline itself is protein-agnostic; this page records what happened when it was run on a real
ENCODE eCLIP experiment, so the claims in the README can be checked rather than taken on trust. The
configs and results for these runs live outside the repository.

The protein is **IGF2BP1**, a cytoplasmic mRNA-binding protein. Models were trained on K562 and then
evaluated, without retraining, on the same protein in HepG2 — a test of whether what the model
learned is specific to one experiment.

## Data

ENCODE GRCh38 eCLIP and total RNA-seq.

| Role | Accession |
|---|---|
| K562 experiment (training) | ENCSR975KIR — IDR peaks ENCFF650LMV, 5,706 |
| HepG2 experiment (evaluation) | ENCSR744GEU |
| Excluded from negatives | both unthresholded replicate peak files per experiment |
| Expressed genes | K562 ENCSR885DVH, HepG2 ENCSR181ZGR |

Peaks were filtered at log2FC ≥ 3 and −log10 p ≥ 3 and resized to a 100 nt window around the peak
centre. Negatives were drawn from expressed genes, matched to each peak on length, chromosome,
strand, region class (UTR / exonic / intronic) and composition, and excluded from every peak in the
input experiment. Splits are by chromosome. Confidence intervals are grouped bootstraps that
resample each peak together with its matched negative, by gene.

Peak region distribution fell out as 73.2% UTR, 22.9% exonic, 3.9% intronic — coherent for a
cytoplasmic mRNA binder, and not imposed by the configuration.

## Results

Two negative-matching strategies were run. The second is the stricter test and is the one the
README quotes.

**GC-matched negatives** — positives and negatives have the same GC content.

| Dataset | n_test | CNN | LR | Dinucleotide baseline | GC baseline |
|---|---|---|---|---|---|
| K562 (train) | 728 | 0.805 [0.775, 0.840] | 0.776 | 0.708 | 0.497 |
| HepG2 (eval) | 580 | 0.801 [0.759, 0.837] | 0.770 | 0.775 | 0.502 |

**Dinucleotide-matched negatives** — each peak's negative is the candidate closest across all 16
dinucleotide frequencies, not GC alone (`negatives.match: dinucleotide`, `gc_candidates: 100`).

| Dataset | n_test | CNN | LR | Dinucleotide baseline | GC baseline |
|---|---|---|---|---|---|
| K562 (train) | 728 | 0.758 [0.717, 0.799] | 0.699 | 0.628 [0.597, 0.660] | 0.491 |
| HepG2 (eval) | 580 | 0.715 [0.664, 0.762] | 0.660 | 0.654 [0.614, 0.701] | 0.532 |

Across five seeds the K562 CNN gives 0.764 ± 0.008.

**CNN against the dinucleotide baseline**, paired bootstrap:

| Dataset | Negatives | Difference | 95% CI | Significant |
|---|---|---|---|---|
| K562 | GC-matched | +0.097 | [+0.066, +0.134] | yes |
| K562 | dinucleotide-matched | +0.129 | [+0.086, +0.177] | yes |
| HepG2 | GC-matched | +0.027 | [−0.022, +0.073] | no |
| HepG2 | dinucleotide-matched | +0.061 | [−0.014, +0.131] | no |

So on the training cell line the CNN keeps a clear advantage over composition under the stricter
negatives. On the other cell line it does not: the advantage halves and the interval crosses zero.
Cross-cell-line transfer also looks weaker than it first appeared — 0.805 → 0.801 under GC matching
but 0.758 → 0.715 under dinucleotide matching. The GC-matched transfer result flattered the model.

In both runs the GC baseline sits at 0.49–0.50 and mean GC is near-identical between positives and
negatives (41.37 vs 41.51 in K562), with no unmatched peaks, so GC itself is controlled.

## The reported motifs are not where the performance comes from

Known-motif enrichment on the dinucleotide-matched K562 run:

| Motif | In positives | In negatives | Odds ratio |
|---|---|---|---|
| UG repeat (UGUGUG) | 8.8% | 4.7% | 1.94 |
| CAUH | 78.7% | 76.2% | 1.16 |
| GGAC | 20.0% | 18.1% | 1.13 |
| GGUG | 24.0% | 28.5% | 0.79 |
| m6A DRACH | 83.7% | 86.8% | 0.78 |
| ARE (AUUUA) | 15.1% | 18.6% | 0.78 |

Only the UG repeat is substantially enriched. DRACH and GGUG are mildly *depleted*, so there is no
m6A-reader signal here despite IGF2BPs being reported m6A readers. De novo discovery agrees:
STREME's significant motifs are GUGUGUGUGUGC (E = 1.7e-07) and the CA-rich CAGUH (E = 0.0018) and
CAGCAACARMWN (E = 0.01), and Tomtom matches the first to CELF-family proteins rather than to
IGF2BP1.

Splitting the test set by whether each sequence contains either pattern shows these motifs are not
what the CNN depends on:

| Test subset | n (pos / neg) | CNN AUC |
|---|---|---|
| All | 364 / 364 | 0.758 [0.723, 0.787] |
| Contains neither pattern | 120 / 177 | **0.772 [0.714, 0.818]** |
| UG repeat only | 53 / 22 | 0.741 [0.592, 0.867] |
| CA-rich only | 173 / 149 | 0.739 [0.688, 0.788] |
| Both | 18 / 16 | 0.618 [0.437, 0.822] |

On sequences containing neither pattern the CNN performs as well as it does overall. Pattern
presence on its own gives an AUC of 0.578, far below the model. The conclusion is that the model has
learned a distributed sequence signal and that the motifs it reports are a readable summary of it,
not the mechanism. Motif extraction from a CNN should be read that way.

## Limitations

- **One protein is not a benchmark.** These numbers describe IGF2BP1 and say nothing about how the
  pipeline performs on proteins with different binding behaviour or sparser peak sets.
- **Dinucleotide matching is partial.** Median L1 distance between a peak and its matched negative
  is 0.263 across the 16 frequencies (95th percentile 0.465), so composition is reduced, not
  eliminated. The residual baseline AUC of 0.628 may be imperfect matching, real motif content, or
  both.
- **Beating the dinucleotide baseline is a conservative claim in the other direction too.** A strong
  motif shifts dinucleotide frequencies, so this baseline can partly detect genuine binding
  preference, and some of the model's real signal is being subtracted along with the confound.
- **Motif identities are unconfirmed.** The UG-rich and CA-rich patterns are reproducible across
  runs but are not established IGF2BP1 motifs. UG enrichment in eCLIP can also reflect co-binding or
  protocol bias; these data cannot separate those.
- **Test leakage was flagged at 9–11%** (sequence similarity between splits, in report mode). Not
  fatal, but the held-out sets are not perfectly independent.
- **Peak calls are taken as truth.** eCLIP peaks are themselves model output, with their own biases.

## Reproducing it

```bash
# one config per cell line, then
nextflow run . --runs runs.csv --evaluate evaluate.csv
```

`runs.csv` lists the training configs; `evaluate.csv` pairs each evaluation config with the model to
apply. Both are described in the README under [Many datasets](../README.md#many-datasets-nextflow).
