# Data processing

`process.py` generates the model training data from the raw (pseudobulk) scATAC-seq data and the reference genome. Peak signal is log10-transformed CPM, using the minimum nonzero value of each cell state as pseudocount, and quantile normalized across cell states. Negative regions are sampled uniformly from the genome away from peaks, with counts per chromosome proportional to chromosome length. Chromosomes are partitioned into 10 groups with similar numbers of peaks, and in split *i*, group *i* is used for testing and group *i* + 1 for validation.

## Outputs

- `data/processed/training_data.h5` (170 MB):
  - `cell_states`: cell state names, in the order of `definitions.CELL_STATES`.
  - `peaks/`: `id`, `chr`, `start`, `end`, and `sequence` of the 444,653 peaks, and their `signal` with shape (444653, 95).
  - `negatives/`: `id`, `chr`, `start`, `end`, and `sequence` of 200,002 random genomic negative regions.
- `data/processed/chr_splits.json`: train/validation/test chromosomes of each of the 10 data splits. This file is tracked in git.

The processed training data, raw scATAC-seq data, and reference genome can be downloaded with `download.py` in the repository root.

## Running

```shell
python pipeline/01_data_processing/process.py
```

This requires the raw scATAC-seq data and the reference genome, and runs on CPU. Negative regions are sampled with a fixed random seed, so rerunning the script should reproduce the released data.
