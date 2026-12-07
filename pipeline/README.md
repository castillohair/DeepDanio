# Pipeline

Computationally intensive steps that produce the data, models, and results used across the repository. Their outputs can be downloaded with [`download.py`](../download.py) in the repository root, so rerunning them is only needed to reproduce or modify them.

Steps are listed in the order they depend on each other. Scripts are run from the repository root, and save their outputs in `data/`.

1. [`01_data_processing`](./01_data_processing/): training data and chromosome splits from raw scATAC-seq data. CPU.
2. [`02_training`](./02_training/): model training on each chromosome split. GPU.
3. [`03_predictions`](./03_predictions/): predictions on all peaks, held-out chromosomes, or custom sequences. GPU recommended.
4. [`04_contributions`](./04_contributions/): selection of cell state-specific peaks, and calculation of their contribution scores (DeepSHAP) in all cell states. GPU.
5. [`05_motif_discovery`](./05_motif_discovery/): motif discovery (TF-MoDISco) in each cell state, and motif clustering across cell states. CPU, and R for clustering.
6. [`06_motif_scanning`](./06_motif_scanning/): matches to the discovered motifs in the selected peaks of each cell state. CPU.
7. [`07_design`](./07_design/): design of synthetic sequences accessible in a target cell state, optionally penalizing matches to a set of motifs. GPU.
