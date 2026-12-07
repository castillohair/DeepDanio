# Interpretation

Contribution scores, motif discovery, and motif analyses of cell state-specific peaks. The outputs of each step can be downloaded with [`download.py`](../download.py) in the repository root, so rerunning them is only needed to reproduce or modify them.

Steps are listed in the order they depend on each other. Scripts are run from the repository root, and save their outputs in `data/`. The first step requires the pretrained model weights and the ensemble predictions on all peaks from [`model`](../model/).

1. [`01_contributions`](./01_contributions/): selection of cell state-specific peaks, and calculation of their contribution scores (DeepSHAP) in all cell states. GPU.
2. [`02_motif_discovery`](./02_motif_discovery/): motif discovery (TF-MoDISco) in each cell state, and motif clustering across cell states. CPU, and R for clustering.
3. [`03_motif_scanning`](./03_motif_scanning/): matches to the discovered motifs in the selected peaks of each cell state. CPU.
4. [`04_motif_contributions`](./04_motif_contributions/): notebook that analyzes motif contributions along differentiation paths.
