# Model

Processing of the training data, training of DeepDanio, and evaluation of its performance. The outputs of each step can be downloaded with [`download.py`](../download.py) in the repository root, so rerunning the steps below is only needed to reproduce or modify them.

Steps are listed in the order they should be run. Scripts are run from the repository root, and save their outputs in `data/`.

1. [`01_data_processing`](./01_data_processing/): training data and chromosome splits from raw scATAC-seq data. CPU.
2. [`02_training`](./02_training/): model training on each chromosome split. GPU.
3. [`03_predictions`](./03_predictions/): predictions on all peaks, held-out chromosomes, or custom sequences. GPU recommended.

[`performance_analysis.ipynb`](./performance_analysis.ipynb) evaluates performance per cell state and per peak, from the predictions on held-out chromosomes.
