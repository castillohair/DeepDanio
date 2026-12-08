# Analysis

Analysis of synthetic sequences' predictions, contributions, and motifs.

`calculate_contributions.py` interprets each sequence twice, as given and with all its inactivating mutations, with DeepSHAP on the ensemble of the models of all chromosome splits. It requires the pretrained model weights and the four sequence tables in `data/synthetic/`.

## Outputs

One HDF5 file, by default `data/synthetic/synthetic_contributions.h5`, with the following datasets:

- `name`, `set`, `kind`: the sequence, its set (`natural` or `synthetic`), and whether it is the sequence as given (`wt`) or after all its mutations (`inactivated`).
- `sequence`: the interpreted sequence.
- `cell_state`: the cell states contributions were computed in.
- `contributions`: shape (n_seqs, n_cell_states, 500, 4). Contributions are hypothetical, so multiplying them by the one-hot sequence gives the actual ones.

The reference seed and the number of references of the run are saved as file attributes.

## Running

```
usage: calculate_contributions.py [-h]
                                  [--cell-states CELL_STATES [CELL_STATES ...]]
                                  [--ref-seed REF_SEED] [--n-refs N_REFS]
                                  [--output OUTPUT]
```

`--cell-states` defaults to the target cell states of the two sequence sets, `evl(50epi)` and `ysl(shield)`, giving 38 sequences in 2 cell states. `--ref-seed` and `--n-refs` are the seed and number of references passed to DeepSHAP.

To obtain the contributions in the paper, run the following:

```shell
python synthetic/03_analysis/calculate_contributions.py --n-refs 50 --ref-seed 20231210
```

This writes `data/synthetic/synthetic_contributions.h5`.

[`analysis.ipynb`](./analysis.ipynb) plots predicted accessibility of the natural against the synthetic sequences, predictions along inactivation, contributions with the matched motifs and the mutated positions marked, and the motif counts of each sequence. It needs the sequence tables, the contributions above, and the discovered motifs.
