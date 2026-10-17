# Pipeline

Computationally intensive steps that produce the data, models, and results used across the repository. Their outputs can be downloaded with [`download.py`](../download.py) in the repository root, so rerunning them is only needed to reproduce or modify them.

Steps are listed in the order they depend on each other. Scripts are run from the repository root, and save their outputs in `data/`.

1. [`01_data_processing`](./01_data_processing/): training data and chromosome splits from raw scATAC-seq data. Runs on CPU.
2. [`02_training`](./02_training/): model training on each chromosome split. Requires a GPU.
3. [`03_predictions`](./03_predictions/): predictions on all peaks and on held-out chromosomes. About 30 minutes on a GPU.
4. [`04_contributions`](./04_contributions/): selection of cell state-specific peaks, and their contribution scores (DeepSHAP) in all cell states. About 1,000 GPU-hours.
5. [`05_motif_discovery`](./05_motif_discovery/): motif discovery (TF-MoDISco) in each cell state, and motif clustering across cell states. 30 to 60 CPU-minutes per cell state, and requires R for clustering.
6. [`06_motif_scanning`](./06_motif_scanning/): matches to the discovered motifs in the selected peaks of each cell state. 15 to 30 CPU-minutes per cell state.
