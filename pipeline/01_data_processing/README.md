# Data processing

`process.py` generates the model training data from the raw scATAC-seq data and the reference genome:

- `data/processed/training_data.h5`: peaks (coordinates, sequences, and normalized signal) and random genomic negative regions (coordinates and sequences).
- `data/processed/chr_splits.json`: train/validation/test chromosomes of each data split. This file is tracked in git.

The processed training data, raw scATAC-seq data, and reference genome can be downloaded with `download.py` in the repository root. To regenerate the processed data:

```shell
python pipeline/01_data_processing/process.py
```
