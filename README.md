# DeepDanio

DeepDanio is a deep learning model trained on pseudobulk single-cell ATAC-seq data from zebrafish embryogenesis, covering cell states from the high stage to the 6-somite stage. This repository contains code associated with our [publication](https://doi.org/10.1101/2024.08.27.609971). The list of cell states, along with their cell type, developmental stage, and lineage, can be found [here](./src/deepdanio/resources/cell_state_metadata.csv).

With this repository you can:

- [Predict accessibility](#predicting-accessibility) of genomic regions or custom sequences.
- [Explore contribution scores and motifs](#contribution-scores-and-motifs) of cell state-specific peaks, or compute them for new sequences.
- [Design synthetic enhancers](#Design-synthetic-cell-state-specific-enhancers) with cell state-specific activity.
- [Reproduce the paper](#reproducing-the-paper): data processing, model training, evaluation, and motif analyses.

## Installation

We recommend using [uv](https://docs.astral.sh/uv/), which can be installed with `curl -LsSf https://astral.sh/uv/install.sh | sh`. Then run:

```
git clone https://github.com/castillohair/DeepDanio
cd DeepDanio
uv sync
source .venv/bin/activate
```

Alternatively, run `pip install -e .` from the repository root in an existing Python 3.11 environment. Either method requires `git` and a C++ compiler:

- macOS: `xcode-select --install`
- Ubuntu/Debian: `sudo apt install git build-essential`
- Amazon Linux/RHEL/Fedora: `sudo dnf install git gcc gcc-c++`

Predictions and contributions of a few sequences run on a regular CPU. Model training and contribution scores at scale require an NVIDIA GPU. See [Requirements](#requirements) for details.

## Downloading data

Pretrained weights, data, and precomputed results are downloaded into `data/` with:

```
python download.py
```

The script asks for confirmation before downloading each group of files. What each workflow needs:

| Workflow | Files |
| --- | --- |
| Predict on custom sequences | model weights |
| Predict on genomic regions | model weights, reference genome |
| Explore precomputed contributions and motifs | contribution scores (26 GB), motifs, motif matches, selected peaks, processed training data |
| Compute contributions and motifs of new sequences | model weights, motifs |
| Design, inactivate, and analyze synthetic enhancers | model weights, synthetic enhancer tables and contributions, processed training data, motifs |
| Evaluate model performance | held-out predictions, raw and processed data |

## Predicting accessibility

DeepDanio is an ensemble of three dilated residual convolutional networks, independently trained on different chromosome-based data splits. We recommend using the ensemble of all three models for general predictions.

```python
from deepdanio import definitions, model, sequence

model_paths = [str(p) for p in definitions.DEEPDANIO_MODEL_PATHS.values()]
keras_model = model.make_model_ensemble(model_paths)
pred = keras_model.predict(sequence.one_hot_encode([seq]))  # shape (1, 95)
```

The model takes 500 bp sequences and outputs one value per cell state, in the order of `definitions.CELL_STATES`. Outputs are log10-transformed CPM, quantile normalized across cell states.

See [`examples/predict.ipynb`](./examples/predict.ipynb) for predictions on genomic regions and custom sequences, and for plotting predictions across cell states.

## Contribution scores and motifs

### Exploring precomputed results

Contribution scores (DeepSHAP) of cell state-specific peaks, and matches to motifs discovered in each cell state, can be loaded as follows:

```python
from deepdanio import data, motif

contribs = data.load_contributions(peak_ids, cell_states)  # shape (n_peaks, n_cell_states, 500)
match_df = motif.load_matches(cell_states)  # one row per match, annotated with motif cluster names
```

See [`examples/plot_peak_contributions_and_motifs.ipynb`](./examples/plot_peak_contributions_and_motifs.ipynb) for a complete example, including plots.

### Computing contributions and motif matches of new sequences

Using `keras_model` from above:

```python
from deepdanio import definitions, interpret, motif, sequence

seqs_onehot = sequence.one_hot_encode(seqs)
hyp_contribs = interpret.compute_contributions(keras_model, seqs_onehot, definitions.CELL_STATES.index(cell_state))
contribs = (hyp_contribs * seqs_onehot).sum(axis=-1)  # shape (n_seqs, 500)
match_df = motif.find_matches(seqs, hyp_contribs, cell_state)
```

`hyp_contribs` are hypothetical contributions, i.e. the contributions each of the four bases would have at each position, with shape (n_seqs, 500, 4). Matches are found with the same criteria as the precomputed ones. Computing contributions takes about 0.2 seconds per sequence and cell state on a GPU, and about 17 seconds on 4 CPU cores.

See [`examples/compute_contributions_and_motifs.ipynb`](./examples/compute_contributions_and_motifs.ipynb) for a complete example, including plots.

## Design synthetic cell state-specific enhancers

Sequences predicted to be accessible in one cell state and inaccessible in others are designed with [Fast SeqProp](https://doi.org/10.1186/s12859-021-04437-5). A design run is described by a JSON configuration, which holds the sequence length, how many sequences to design at once, the iteration cap, and the weight of each loss term. In addition, a set of motifs to penalize can be specified to design sequences that achieve the same goal through a different regulatory grammar. The target cell state is provided separately as a command line argument.

```shell
python synthetic/01_de_novo_design/design.py synthetic/01_de_novo_design/configs/evl.json --cell-state 'evl(50epi)'
```

This writes the designed sequences, their predictions in all cell states, and diagnostic plots to `data/synthetic/designs/evl/`. A GPU is recommended.

## Reproducing the paper

Computationally intensive steps are run as scripts, and their results are analyzed in notebooks. The outputs of every script can be downloaded with `download.py` instead of recomputed.

Each of the following folders contains its own README with more information:

- [`model`](./model/): model training and evaluation.
- [`interpretation`](./interpretation/): motif discovery pipeline and analysis of motif contributions across cell states.
- [`synthetic`](./synthetic/): enhancer analysis based on DeepDanio-designed sequences, including *de novo* sequences with cell state-specific activity and sequences with model-selected inactivating mutations.

## Repository layout

- [`src/deepdanio`](./src/deepdanio/): Python package with code shared across the repository.
- [`examples`](./examples/): notebooks showing how to use DeepDanio.
- [`download.py`](./download.py): downloads data, model weights, and precomputed results.
- [`model`](./model/): data processing, model training, and evaluation.
- [`interpretation`](./interpretation/): contribution scores and motif analyses.
- [`synthetic`](./synthetic/): design of synthetic enhancers.
- [`data`](./data/): downloaded and generated files. Only `processed/chr_splits.json`, with the chromosomes of each data split, is tracked in git.

## Requirements

- **Hardware**: Model training, contribution scores calculations, and sequence design at scale require an NVIDIA GPU. Motif discovery runs on CPU, and motif clustering requires R (see [`interpretation/02_motif_discovery`](./interpretation/02_motif_discovery/)).
- **OS**: Tested on macOS (Apple Silicon) and Linux. On Linux x86_64, the CUDA runtime required by TensorFlow is installed as a Python dependency, so only the NVIDIA driver is needed on the host.
- **Python**: 3.11. Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`. Notable ones:
  - `tensorflow` 2.14 with Keras 2. Versions 2.16 and later default to Keras 3, which may not work with this repository.
  - A [modified version of SHAP](https://github.com/castillohair/shap) for DeepSHAP on genomic sequences, installed from GitHub and compiled during installation.
  - `leidenalg` 0.11, needed to reproduce the released motifs.

## Citation

If you use DeepDanio, please cite our [publication](https://doi.org/10.1101/2024.08.27.609971).
