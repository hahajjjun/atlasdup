# atlasdup

Find duplicated cells and mislabelled samples in single-cell atlases that were merged from many studies.

Merging public datasets can go wrong without any error message: one matrix is loaded once per sample, the same patients arrive under two accession numbers, or a pooled matrix gets a single sample name.

This matters more as large collections are assembled automatically, including for training models, and are reused
without anyone looking at each study.

`atlasdup` reads the raw counts once and writes a report.

## What it checks

| Flag | Meaning | Typical cause |
|---|---|---|
| `identical_within_study` | the same counts appear more than once in a study | a merged matrix loaded once per sample |
| `identical_between_studies` | the same counts appear in two studies | data deposited or collected twice |
| `same_cells_between_studies` | same barcodes and depth in two studies, different counts | the same reads processed again |
| `shared_barcodes_within_study` | samples of one study share barcodes beyond chance, different counts | reads assigned to the wrong sample, or one library processed twice |
| `merged_sample_names` | cell names of one sample hold several original names | a pooled matrix given one sample name |
| `not_raw_counts` | decimal, negative or non-finite values | normalised data |

A flag is a reason to look, not a verdict. `atlasdup` never changes your data.

## Install

```bash
pip install atlasdup          # once it is on PyPI
pip install .                 # from this folder
```

Python 3.10 or later.

## Use

First look at the file. This lists where counts are stored and which columns could name studies and samples:

```bash
atlasdup atlas.h5ad --inspect
```

Then scan it:

```bash
<<<<<<< HEAD
# raw counts in X, sample and study are columns of obs
=======
# raw counts in X; sample and study are columns of obs
>>>>>>> 5869dd1ac54282b7dc0ce7aea3062af2c251c3a9
atlasdup atlas.h5ad --sample sample --study study --label cell_type -o out

# X is normalised and the raw counts are elsewhere (common in public files)
atlasdup atlas.h5ad --matrix raw/X --sample sample --study study -o out

# cell names were replaced, but a column still holds the 10x barcode
atlasdup atlas.h5ad --sample sample --study study --barcode barcode -o out

# 10x-style .h5 with a separate metadata table
atlasdup counts.h5 --metadata metadata.csv.gz --cell barcode --sample sample --study study -o out
```

```python
import atlasdup

result = atlasdup.scan("atlas.h5ad", sample_key="sample", study_key="study", label_key="cell_type")
result.flagged                      # one row per flagged study
keep = ~result.cells["extra_copy"]  # keeps the first of each group of identical cells
```

### Choosing the inputs

| Input | What to give |
|---|---|
<<<<<<< HEAD
| counts | raw counts, before normalisation and with all genes if possible. CSR is read in blocks, CSC and dense matrices are read into memory |
=======
| counts | raw counts, before normalisation and with all genes if possible. CSR is read in blocks; CSC and dense matrices are read into memory |
>>>>>>> 5869dd1ac54282b7dc0ce7aea3062af2c251c3a9
| `--sample` | the smallest unit that was sequenced separately (library), not the patient |
| `--study` | the source: accession number, paper or dataset. Without it, all cells count as one study |
| cell names or `--barcode` | the original 10x barcode, needed for the barcode checks |

Several files must first be joined into one, on the same genes. Seurat objects must be converted to `.h5ad`.

### When a check could not run

"Nothing found" can mean "not tested". The report opens with a warning when many cells have too few genes, no readable
barcode, no sample name or no raw counts. `studies.tsv` gives these shares per study (`too_few_genes`, `no_barcode`,
`not_raw`).

### Changing thresholds

All thresholds are options (`atlasdup --help`). The two that depend on the data:

<<<<<<< HEAD
- `--whitelist-size`: number of possible barcodes, 737,280 for 10x v2 (default). Newer 10x chemistry has several million.
  The default is then the cautious choice, because it expects more overlap by chance.
- `--min-genes`: 200 by default. Targeted panels need a lower value. Check then that unrelated samples are not flagged.
=======
- `--whitelist-size`: number of possible barcodes, 737,280 for 10x v2 (default). Newer 10x chemistry has several million;
  the default is then the cautious choice, because it expects more overlap by chance.
- `--min-genes`: 200 by default. Targeted panels need a lower value; check then that unrelated samples are not flagged.
>>>>>>> 5869dd1ac54282b7dc0ce7aea3062af2c251c3a9

`--fail-on-flag` exits with status 2 when a study is flagged, for use in a pipeline.

## Output

| File | Content |
|---|---|
| `report.md` | summary to read first |
| `studies.tsv` | every study, with its measures and the problems found (`issues`) |
| `study_pairs.tsv` | number of identical cells between studies |
| `sample_pairs.tsv` | samples sharing barcodes: overlap, enrichment over chance, depth correlation |
| `merged_samples.tsv` | samples with several original names, with examples |
| `cells.tsv.gz` | every cell: duplicate group and whether it is an extra copy |
| `run.json` | input, summary and thresholds |

## How it works

- **Identical cells.** Each cell gets a 64-bit hash of all its genes and counts, whatever their order. Cells with
  fewer than 200 genes are left out, because small profiles can agree by chance.
- **Shared barcodes.** Droplet barcodes come from a fixed list, so two samples share some by chance: about
  `n1 * n2 / 737,280` for 10x v2. A pair of samples counts only if it shares at least 50 barcodes and 10 times the
  chance number, and either the depth of the shared cells agrees (correlation of log total counts above 0.8) or
  they make up at least 30% of the smaller sample.
- **Sample names.** The barcode is removed from each cell name. If what is left differs inside one sample, several
  samples may have been merged. Lane or replicate numbers look the same, so check the examples.


## Limits

- Barcode checks need the 10x barcode in the cell name, and see only pairs above the thresholds.
- Identical counts are found only when genes were not changed for one of the copies (other annotation, gene filter
  or ambient correction). The barcode check can still find those cells.
- The cause of a flag is not determined. Different cells of the same patient in two studies are not found.
- `extra_copy` marks identical cells only. When copies have different sample names, it cannot tell which is right.