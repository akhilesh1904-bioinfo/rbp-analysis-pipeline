# RBP Analysis Pipeline

[![tests](https://github.com/akhilesh1904-bioinfo/rbp-analysis-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/akhilesh1904-bioinfo/rbp-analysis-pipeline/actions/workflows/tests.yml)

Train and evaluate sequence-based models of RNA-binding protein (RBP) binding from ENCODE eCLIP peaks, with negatives that control for length, chromosome and GC content, so reported performance reflects sequence preference rather than composition bias.

It has been run on real ENCODE data: see [docs/validation.md](docs/validation.md) for results on IGF2BP1 eCLIP, including a cross-cell-line test and the limitations of the performance claims.

For each protein the pipeline:

1. Validates the eCLIP BED (accepts `chr1` or `1` naming; optional ENCODE significance filters; optional fixed-width window)
2. Generates negatives matched to each peak's **length, chromosome, strand and GC content** (and optionally its **region class**: UTR, exonic or intronic), each lying entirely inside a region set you choose, then **checks** that negatives resemble positives in region and strand
3. Extracts sequences in the **RNA sense** (minus-strand peaks are reverse-complemented)
4. Trains a 1D CNN and a k-mer logistic regression on a **chromosome-held-out split**
5. Evaluates on the test set with ROC-AUC, PR-AUC, precision, recall, F1, MCC, Brier score, confusion matrices and calibration, with **bootstrap 95% CIs** that resample each peak together with its matched negative (or all pairs from one gene), **paired significance tests** (CNN vs LR vs **GC-only** and **dinucleotide-composition** baselines) and optional **multi-seed** mean ± SD
6. Checks for **sequence leakage**: val/test sequences identical to, reverse-complementary to, or sharing a 20-mer with training sequences (report or remove)
7. Validates the **genome build** (GRCh38 vs GRCh37 by chr1 length) and flags peaks that run past chromosome ends
8. Annotates peaks as UTR / exonic / intronic / intergenic, **strand-aware**
9. **Interprets the models**: in-silico mutagenesis (or saliency) on held-out test peaks, aggregated by position and k-mer; CNN filter motifs; top logistic-regression k-mers; known-motif enrichment; de novo motifs with **STREME** and comparison with known RBP motifs by **Tomtom**; optional **g:Profiler** enrichment of bound genes against an explicit background
10. Writes a **self-contained HTML report** (all figures embedded, with a warnings box for anything that undermines the result), a predictions table, figures, metrics, a run log, an optional Word report, full run metadata and the trained models, which `rbp-pipeline predict` and `rbp-pipeline evaluate` reuse on new data

## Installation

```bash
git clone https://github.com/akhilesh1904-bioinfo/rbp-analysis-pipeline.git
cd rbp-analysis-pipeline
conda env create -f environment.yml      # Python, PyTorch, bedtools, samtools, MEME Suite, Node.js
conda activate rbp-pipeline
rbp-pipeline --version
```

Without conda: install `bedtools` and `samtools` with your package manager, then `pip install -e ".[dev]"`. MEME Suite (for STREME/Tomtom) is optional; without it those two steps are skipped with a note.

**Docker** (everything included: bedtools, samtools, MEME Suite, the Word-report tooling; CPU PyTorch):

```bash
docker pull ghcr.io/akhilesh1904-bioinfo/rbp-analysis-pipeline:latest
docker run --rm -v "$PWD":/data -v ~/ref:$HOME/ref ghcr.io/akhilesh1904-bioinfo/rbp-analysis-pipeline:latest \
    rbp-pipeline run my_protein.yaml
```

(or build it yourself: `docker build -t rbp-pipeline .`). Mount every folder your config points to at the same path inside the container.

**Try it without downloading anything:** `rbp-pipeline demo --out demo` writes a small synthetic genome, annotation, peak files for two made-up proteins (one in two "cell lines") and ready-made configs; a run takes under a minute.

## Quick start

```bash
rbp-pipeline default-config > my_protein.yaml     # commented template
# edit name, input and reference paths
rbp-pipeline validate my_protein.yaml             # checks every setting and file before running
rbp-pipeline make-regions --gtf genes.gtf --out-dir ~/ref   # optional: stranded UTR/exonic/intronic BEDs
rbp-pipeline run my_protein.yaml
```

Any setting can be overridden for a single run:

```bash
rbp-pipeline run my_protein.yaml --set negatives.strategy=shuffle --set name=MY_PROTEIN_shuffle
```

See [`example/config.yaml`](example/config.yaml) for a real configuration and [`config/default.yaml`](config/default.yaml) for every option.

| Command | What it does |
|---|---|
| `rbp-pipeline run CONFIG` | the whole analysis: negatives, training, evaluation, interpretation, reports, saved models |
| `rbp-pipeline validate CONFIG` | check every setting and input file without running |
| `rbp-pipeline default-config` | print a commented config template |
| `rbp-pipeline make-regions --gtf GTF --out-dir DIR` | stranded UTR / exonic / intronic region BEDs for negatives |
| `rbp-pipeline predict --model RUN_DIR --input BED --out DIR` | score any BED with a run's saved models |
| `rbp-pipeline evaluate CONFIG --model RUN_DIR` | test a run's models on another dataset (e.g. another cell line) without retraining |
| `rbp-pipeline compare RUN_DIR... --out DIR` | side-by-side report of several runs and evaluations |
| `rbp-pipeline demo --out DIR` | small synthetic dataset with configs, for trying everything out |

Start with **`<name>_report.html`** in the results folder: one file with the headline numbers, a warnings box, negatives QC, all metrics and figures, what the models learned, the top held-out peaks, methods and the exact configuration.

### Getting the input data

Peaks come from an eCLIP experiment. For human RBPs that usually means
[ENCODE](https://www.encodeproject.org/): search for your protein, filter the assay to **eCLIP** and the
assembly to **GRCh38**, and open the experiment for the cell line you want. Three kinds of file are
useful, and they map onto three config settings:

| ENCODE output type | Config setting | Why |
|---|---|---|
| **IDR thresholded peaks** | `input` | The reproducible peak set — the positives. One file per experiment. |
| **peaks** (unthresholded, one per replicate) | `negatives.exclude` | Every site with any signal, so negatives are not drawn from weakly bound regions that simply missed the significance cut. |
| RNA-seq **gene quantifications** for the same cell line | `negatives.expressed_genes` | Restricts negatives to genes actually expressed there, so the model cannot separate bound from unbound by expression. |

Only the first is required. The other two make the negatives considerably harder to tell apart for the
wrong reasons, which is the whole point of the comparison — see
[Limitations of the negatives](#limitations-of-the-negatives).

The RNA-seq quantifications come from a separate ENCODE experiment on the same cell line, not from the
eCLIP one. Take both replicates if they are there; the setting accepts a list.

Every ENCODE file downloads gzipped and can be used as it comes.

### Reference files

| File | Use | How to get it |
|---|---|---|
| Genome FASTA | sequences | GENCODE `GRCh38.primary_assembly.genome.fa` (chr-prefixed names) |
| Region BED for negatives | where negatives are drawn from | see below |
| GTF (optional) | region annotation | GENCODE `gencode.v*.primary_assembly.annotation.gtf` |

Both come from the same GENCODE release — mixing releases between the genome and the annotation is a common
cause of coordinates that do not line up. The genome is about 3 GB compressed, so allow time:

```bash
R=50        # current GENCODE human release; any recent one works if both files match
mkdir -p ~/ref && cd ~/ref
curl -O "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_$R/GRCh38.primary_assembly.genome.fa.gz"
curl -O "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_$R/gencode.v$R.primary_assembly.annotation.gtf.gz"
gunzip GRCh38.primary_assembly.genome.fa.gz      # leave the genome decompressed (see below)
samtools faidx GRCh38.primary_assembly.genome.fa # one-off index; makes sequence extraction fast
```

The GTF can stay gzipped. Check the release number at
[gencodegenes.org/human](https://www.gencodegenes.org/human/) before running the above.

Inputs may be gzipped. Peak BEDs, region BEDs, exclusion BEDs, expression tables, the GTF and the genome FASTA are all read transparently whether plain or `.gz`, so ENCODE and GENCODE downloads can be used as they come — compression is detected from the file contents, not the name. One caveat: `samtools faidx` cannot index a plain-gzip FASTA (it needs `bgzip`), so a gzipped genome falls back to reading the FASTA directly, which is slow for GRCh38. Keep the genome decompressed or bgzip-compressed; everything else can stay as downloaded.

Choose the negative region set to match where your protein binds: proteins that bind mature mRNA need UTR/exon negatives, intron-binding proteins need intron negatives. The simplest option is to let the pipeline build stranded region sets from the GTF (`negatives.source: gtf`, see [Strand and region matching](#strand-and-region-matching)). To make reusable stranded BEDs for `reference.genes_bed` instead:

```bash
rbp-pipeline make-regions --gtf gencode.v50.primary_assembly.annotation.gtf --out-dir ~/ref
# writes *.UTR.stranded.bed, *.exonic.stranded.bed, *.intronic.stranded.bed and *.genic.stranded.bed
```

Region BEDs need a strand in column 6; unstranded files (for example exons merged across strands) let negatives land antisense to genes and trigger a warning.

## Outputs

Results go to `<output_dir>/<name>/`:

| File | Contents |
|---|---|
| `<name>_report.html` | self-contained report (open in any browser; figures embedded, so it can be emailed or archived as one file) |
| `<name>_predictions.csv` | every peak with CNN/LR scores, `split`, `seen_in_training`, region and gene |
| `<name>_metrics.json` / `.csv` | all test metrics with 95% CIs, paired model comparisons, seed mean ± SD, leakage summary |
| `leakage_flags.csv` | val/test sequences resembling training sequences, with the reason |
| `negatives_qc.csv` | region-class and antisense fractions of positives vs negatives |
| `negatives_exclude.bed` | merged intervals negatives were not allowed to overlap |
| `unmatched_peaks.csv` | peaks that got no matched negative (and so are left out of the paired splits), with their GC |
| `figures/` | ROC and precision-recall curves (with GC baseline), calibration, confusion matrices, score distributions, CNN training curve |
| `interpretation/` | CNN position and k-mer importance, filter motifs (`.meme`), LR k-mer coefficients, known-motif enrichment, STREME motifs, Tomtom matches, g:Profiler results, `interpretation_summary.json` |
| `figures/interp_*.png` | importance profile around the peak centre, per-base importance logos for top test peaks, CNN filter logos, top CNN and LR k-mers, STREME motif logos |
| `<name>_report.docx` | Word summary report (needs Node.js; `steps.report`) |
| `pipeline.log`, `run_info.json` | full log; exact config and software versions |
| `<name>_cnn.pt`, `<name>_lr.joblib`, `<name>_composition.joblib`, `model_card.json` | saved models and what is needed to reuse them (`rbp-pipeline predict` / `evaluate`) |
| `positives.fa`, `negatives.fa`, `*_negatives.bed` | intermediate data |

Only peaks with `split == test` were unseen during training. Scores for train/val peaks are optimistic and should not be used as evidence of performance.

## Why GC matching and the GC baseline matter

eCLIP peaks often lie in exons and UTRs, which are GC-richer than the introns that dominate randomly sampled genic background. With unmatched negatives, a model can score a high AUC simply by detecting GC content. Every run prints the mean GC of positives and negatives and a GC-only baseline AUC. A model is learning something beyond composition only to the extent that it beats this baseline.

In practice the difference is large: with negatives shuffled anywhere within genes, GC content alone can reach an AUC around 0.8 for exon- and UTR-binding proteins, so a model's headline AUC says little until it is compared with this baseline. With GC-, strand- and region-matched negatives the baseline falls to about 0.5, and whatever the models achieve above it is sequence signal.

A second baseline, **dinucleotide composition**, is a logistic regression on the 16 dinucleotide frequencies, trained on the training chromosomes. It shows how far composition beyond GC (CpG and UpA depletion, purine richness) separates positives from negatives. Read it with care: a strong motif also shifts dinucleotide frequencies, so this baseline can partly detect real binding preference, and a model beating it is a conservative claim.

`negatives.match: dinucleotide` (experimental) picks, among each peak's candidates, the one closest in all 16 dinucleotide frequencies rather than in GC alone; `negatives.max_gc_diff` still applies. Matching 16 numbers needs more candidates (`gc_candidates: 50` or more), and the run reports the dinucleotide distance within pairs either way.

## Strand and region matching

GC is not the only shortcut. Two more are checked and controlled:

- **Strand.** Sequences are read on the peak's strand. If a negative region is placed on a gene on the other strand, its sequence is the reverse complement of a transcript, which a model can tell apart from real mRNA. With `negatives.strand_aware: true` (default) '+' peaks are only placed in '+' regions and '-' peaks in '-' regions. This needs a strand in column 6 of `reference.genes_bed`; an unstranded file (for example exons merged across strands) triggers a warning. Build stranded files once with:

  ```bash
  rbp-pipeline make-regions --gtf ~/ref/gencode.v50.primary_assembly.annotation.gtf --out-dir ~/ref
  ```

  or let the pipeline build them with `negatives.source: gtf`.
- **Region class.** Peaks of mRNA-binding proteins are mostly UTR; exon-drawn negatives are mostly coding sequence. With `negatives.source: gtf` and `negatives.match_region: true`, each peak's negatives come from its own class (UTR, exonic = exon minus UTR, intronic = gene minus exons), on the same strand. Intergenic peaks draw from all chosen classes.
- Every placement lies **entirely** inside a region (bedtools `shuffle -incl` alone only guarantees the start).
- **QC.** With `reference.gtf` set, negatives are annotated like positives and the run prints both region breakdowns, the share of negatives antisense to a gene, the share in their peak's own class, and a warning when they differ (`negatives_qc.csv`, `negatives_qc` in the metrics JSON).

```yaml
negatives:
  strategy: gc-matched
  gc_candidates: 30
  source: gtf
  region_classes: [UTR, exonic]     # mRNA-binding protein; add intronic for intron binders
  match_region: true
```

## Expression matching and exclusions

- **Expressed genes.** A region in a gene the cell line does not express cannot be bound, so a negative drawn there is easy to tell apart from a peak for reasons unrelated to binding. `negatives.expressed_genes` restricts negatives to genes expressed in the cell line the eCLIP was done in. It takes either a gene list (symbols or Ensembl IDs, one per line) or one or more expression tables with a TPM column, such as ENCODE RSEM gene quantifications for that cell line; several tables (e.g. replicates) are averaged and genes with mean TPM of at least `negatives.min_tpm` count as expressed. Regions are clipped to those genes' bodies on the same strand, so this combines with region and strand matching. Needs `reference.gtf`. The run reports how much of each region set is kept and the share of genic peaks that fall in expressed genes; a low share suggests expression data from another cell line or a threshold that is too strict.
- **What negatives avoid.** Negatives never overlap, on either strand, the peaks used, every line of the input BED at its original coordinates (including peaks removed by the significance filters or narrowed by `peaks.window`), or any BED listed in `negatives.exclude`. IDR peaks are a conservative subset, so a site that is bound but just missed the threshold would otherwise make a "negative" that is really a positive. Adding each replicate's full peak set to `negatives.exclude`, optionally with `negatives.exclude_padding`, guards against that. The merged exclusion set is written to `negatives_exclude.bed`.

```yaml
negatives:
  expressed_genes: [K562_rep1_gene_quantifications.tsv, K562_rep2_gene_quantifications.tsv]
  min_tpm: 1
  exclude: [rep1_all_peaks.bed, rep2_all_peaks.bed]
  exclude_padding: 50
```

## Limitations of the negatives

Matched negatives remove the most obvious shortcuts, not all of them. Keep these in mind when reading a result:

- **GC matching does not match dinucleotide composition.** Two sequences with the same GC can differ in CpG, UpA or other dinucleotides, which differ between UTRs, coding sequence and introns and which a CNN can learn.
- **Region matching is not transcript matching.** A negative in the same region class and strand may sit in a different isoform, a retained intron or an unspliced transcript, and its local structure, conservation and position along the transcript are not matched.
- **Expression matching is coarse.** It works at the gene level with one threshold; it does not match expression level, isoform usage or the subcellular location of the RNA.
- **Negatives can still contain real binding sites.** eCLIP misses weak, transient and low-coverage sites, so some negatives are unlabelled positives. This lowers measured performance and blurs motifs rather than inflating them.
- **Held-out chromosomes are not independent biology.** Paralogous genes, repeat families and shared regulatory programmes span chromosomes, and the leakage check finds only near-identical sequence. Performance on held-out chromosomes can still be optimistic for genuinely new transcripts.
- **One experiment, one cell line.** A model trained on one eCLIP experiment learns that experiment's binding together with its cell line's transcriptome and the assay's biases (crosslinking preferences, mappability). How well it transfers to another cell line or replicate is a separate question that held-out chromosomes do not answer.
- **Uncertainty covers one test split.** Bootstrap intervals resample the test set; they do not include variation from choosing other test chromosomes or from the negative sampling itself (rerunning with a different `seed` shows the latter).

## Reusing trained models

Every run saves its models with a `model_card.json` that records the sequence length, k-mers, peak window, genome, and which chromosomes were used for training, validation and testing.

```bash
# score any BED (sequences read on each interval's strand, resized as in training)
rbp-pipeline predict --model results/MY_PROTEIN --input candidate_sites.bed --out scored/

# test the models on another dataset without retraining, e.g. the same protein in another cell line
rbp-pipeline evaluate other_cell_line.yaml --model results/MY_PROTEIN
```

`predict` writes `predictions.csv` with CNN, LR and ensemble scores and a `model_saw_chromosome` column; scores on the training and validation chromosomes are optimistic.

`evaluate` takes a normal config for the new dataset (its own `name`, `input`, references and negative settings, e.g. that cell line's `expressed_genes`). Peaks, negatives, pairing and QC are built exactly as in `run`, but the split chromosomes are taken from the models and only the new dataset's test chromosomes are scored, so no locus the models were trained on is evaluated; the same site bound in both cell lines would otherwise count as transfer. It reports all test metrics with grouped bootstrap CIs, the GC and dinucleotide baselines (the latter refit on the new dataset's training chromosomes), and the models' AUC on their own test set next to the new one. A drop between the two measures how much of what the models learned was specific to the training experiment, though differences in the transcriptome between cell lines contribute to it too.

## Many datasets: Nextflow

`main.nf` runs one `rbp-pipeline run` per dataset in parallel, tests trained models on other datasets, and compares everything at the end. Each dataset is an ordinary config, so anything that works with `rbp-pipeline run` works here.

```bash
# runs.csv:      config                       evaluate.csv:   config,model
#                configs/PROTEIN_A_K562.yaml                  configs/PROTEIN_A_HepG2.yaml,PROTEIN_A_K562
#                configs/PROTEIN_B_K562.yaml
nextflow run akhilesh1904-bioinfo/rbp-analysis-pipeline --runs runs.csv --evaluate evaluate.csv

nextflow run akhilesh1904-bioinfo/rbp-analysis-pipeline -profile test   # the synthetic demo, end to end
```

- Config paths in the sheets are relative to the sheet. `model` in `evaluate.csv` is the `name` of a run in `runs.csv`; evaluation configs need names of their own. Names are checked before anything starts.
- Results go to `--outdir` (default `results/`): one folder per dataset with its HTML report, plus `compare/compare_report.html`.
- `-resume` reruns only what changed. GTF indexes and region sets are built once and shared (`--cache_dir`, default `.rbp_cache/` in the launch folder; the same cache is used by single runs when `RBP_PIPELINE_CACHE` is set).
- `--set 'model.epochs=20,evaluation.n_seeds=5'` overrides settings for every dataset; `--cpus` sets threads per dataset (capped at the machine's cores).
- `-profile docker` runs every step in the container. Give the folders your configs refer to with `--data_dirs ~/ref` so they are visible inside it (the launch folder always is).

## Recommended settings for reporting results

```yaml
evaluation:
  n_seeds: 5          # mean ± SD over 5 CNN trainings
  bootstrap: 1000     # 95% CIs and paired tests
  bootstrap_unit: gene   # resample whole genes (needs reference.gtf)
split:
  leakage: remove     # compare with `report` to see whether near-duplicates inflate performance
model:
  weight_decay: 0.0001   # optional: reduces CNN overfitting (check the training curve)
```

A model comparison counts as significant only when the paired bootstrap interval for the AUC difference excludes zero. With a few hundred test sequences, AUC differences below about 0.03 are usually within noise.

### Matched pairs and uncertainty

Each negative is chosen for one peak, so a peak and its negative are not independent observations, and several peaks often fall in the same gene or UTR. Treating every test sequence as independent therefore makes confidence intervals too narrow.

- `split.balance: paired` (default) keeps each peak together with its own negative in every split. Peaks without a negative (no usable candidate, or its negative removed by the leakage check) and negatives whose peak is gone are dropped, so the test set is made of complete pairs. `random` downsamples the larger class at random, as before v0.6.0.
- `evaluation.bootstrap_unit` sets what the bootstrap resamples: `pair` (default; a peak with its negative), `gene` (all pairs whose peak lies in one gene; peaks outside genes count as their own unit; needs `reference.gtf`) or `sequence` (each sequence on its own, as before v0.6.0). The paired model comparisons use the same unit. `gene` gives the most conservative intervals.
- Every run reports how many peaks got no matched negative, their GC compared with matched peaks, and the GC difference within pairs (`matching` in the metrics JSON, `unmatched_peaks.csv`). If many peaks are unmatched, and especially if they differ in GC, the test set no longer represents all peaks: add candidates (`negatives.gc_candidates`) or widen the region classes.
- `negatives.max_gc_diff` (e.g. `0.05`) refuses candidates more than that GC fraction from their peak. Matches become tighter, at the price of more unmatched peaks; compare the two counts before choosing.

Intervals still describe resampling of one test set on fixed test chromosomes; they do not include the variation from choosing different test chromosomes.

## Interpreting the models

The interpretation step (`steps.interpretation`, on by default) asks what sequence features the models use and whether they match what is known about the protein.

| Analysis | Data | Output |
|---|---|---|
| CNN in-silico mutagenesis (`method: ism`) or gradient x input (`saliency`) | top `n_sequences` held-out **test** positives by CNN score | `cnn_position_importance.csv`, `cnn_kmer_importance.csv`, `cnn_importance.npz` |
| CNN first-layer filters as motifs, ranked by influence (drop in mean logit when zeroed) | same | `cnn_filter_motifs.csv` / `.meme` |
| LR coefficients | training set | `lr_kmer_coefficients.csv` |
| Known motifs (IUPAC, Fisher test, BH) | all positives vs matched negatives | `known_motif_enrichment.csv` |
| STREME de novo motifs (RNA alphabet) | all positives vs matched negatives | `streme_motifs.csv`, `streme/` |
| Tomtom against a motif database | STREME motifs + CNN filters | `tomtom_best_matches.csv` |
| PWM export of every learned motif | STREME motifs + CNN filters | `learned_motifs.meme`, `learned_motifs.jaspar` (for Tomtom, FIMO, JASPAR tools) |
| g:Profiler (GO, KEGG, Reactome) | genes with peaks vs background | `enrichment_gprofiler.csv` |

Notes:

- **Use `model.lr_kmers: [3, 4, 5]`** if you want readable LR k-mers; the default `[2, 3]` keeps earlier results reproducible but cannot show 4-mers such as GGAC. LR coefficients are conditional on overlapping k-mers, so read them as candidates.
- **Motif database for Tomtom:** download the MEME Suite motif databases (`motif_databases.12.*.tgz` from meme-suite.org) and set `interpretation.motif_db` to `motif_databases/RNA/Ray2013_rbp_Homo_sapiens.meme` (RNAcompete motifs for human RBPs; other files in `RNA/` work too).
- **Known motifs** checked by default: a small panel of RNA sequence elements frequently reported for RBPs — GGAC (Biswas et al. 2019, *Nat Commun*), CAUH (Hafner et al. 2010, *Cell*), the m6A consensus DRACH (Huang et al. 2018, *Nat Cell Biol*), GGUG (Lerga et al. 2001, *J Biol Chem*), UG repeats (Buratti & Baralle 2001, *J Biol Chem*) and the AUUUA ARE pentamer. Replace or extend it per protein with `interpretation.known_motifs` (name: IUPAC sequence).
- **Enrichment background:** genes with eCLIP peaks are long and well expressed, so testing them against every annotated gene mostly recovers "expressed in this cell line". The default background is genes overlapped by any peak or negative region (the universe the peaks were sampled from). Best is a list of genes expressed in the eCLIP cell line (`interpretation.background_genes`, one symbol per line). Query and background are restricted to protein-coding genes (`protein_coding_only`), the background is applied over annotated genes only (g:Profiler `custom_annotated`), and the run logs the effective background size g:Profiler used, warning if it is much larger than the list sent. g:Profiler needs internet access at run time; if the request fails the run continues and records the failure.
- Attributions explain the model, not the biology directly: with GC-matched, region-matched negatives the features the CNN uses are candidates for sequence preference; with shuffled negatives they will largely reflect composition.

## Project structure

```
src/rbp_pipeline/
  config.py              YAML config, overrides, validation
  io_utils.py            transparent reading of plain or gzipped inputs
  genome.py              chromosome naming, FASTA access, strand-aware fetching
  preprocessing.py       BED parsing, filters, windowing
  negative_sampling.py   length/chromosome/strand(/region)-matched candidates, exclusions, GC matching, region QC
  expression.py          expressed-gene lists / TPM tables, clipping negative regions to expressed genes
  inference.py           saving and loading models (model_card.json), scoring new BEDs
  sequence_extraction.py RNA-sense sequences, FASTA output
  dataset.py             chromosome splits, one-hot and k-mer encodings
  models.py              CNN and logistic regression
  training.py            training + test-set scoring
  evaluation.py          metrics, bootstrap CIs, paired comparisons, seed summaries
  leakage.py             exact / reverse-complement / shared k-mer overlap between splits
  annotation.py          strand-aware UTR/exonic/intronic annotation, stranded region sets (bedtools)
  attribution.py         CNN ISM / saliency, k-mer and position aggregation, filter motifs, LR k-mers
  motifs.py              known-motif enrichment, MEME format, STREME and Tomtom wrappers
  enrichment.py          g:Profiler gene-set enrichment with an explicit background
  logos.py               sequence logos (matplotlib)
  interpretation.py      runs the interpretation step and writes its tables and figures
  reporting.py           figures, tables, Word report, methods text, run metadata
  html_report.py         self-contained HTML report, warnings, composition figure
  compare.py             cross-dataset comparison (table, curves, regions, learned features)
  demo.py                synthetic demo dataset
main.nf, nextflow.config Nextflow workflow (many datasets, evaluations, comparison)
Dockerfile, docker/      container with every external tool
  pipeline.py            runs the steps in order
  cli.py                 `rbp-pipeline` command
tests/                   pytest suite, including end-to-end runs on synthetic genomes
docs/validation.md       results on real ENCODE eCLIP data, with limitations
```

## Tests

```bash
pytest
```

Tests run automatically on every push via GitHub Actions. End-to-end tests build small synthetic genomes with planted motifs and need `bedtools` and `samtools`; they check that the CNN's top k-mers and filters recover the planted motif. STREME, Tomtom and g:Profiler are tested with recorded outputs, so the suite needs neither MEME Suite nor internet access. A second job runs the Nextflow workflow on the demo dataset, and the Docker workflow builds the image, runs the same demo inside it, and publishes it from `main`.

## Original command-line interface

The original flag-based script still works and maps onto the same pipeline:

```bash
python run_rbp_analysis.py --input peaks.bed --name MY_PROTEIN \
    --genome GRCh38.fa --genes-bed exons.bed --window 100 --skip-report
```

## Citation

If you use this pipeline, please cite it using [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button gives APA and BibTeX).

## License

MIT — see [`LICENSE`](LICENSE).
