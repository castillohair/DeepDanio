# Motif scanning

`scan_motifs.py` finds matches to the discovered motifs in the selected peaks of each cell state. It requires the processed training data, the selected peaks and contributions from [`01_contributions`](../01_contributions/), and the motifs, seqlets, motif clusters, and cluster names from [`02_motif_discovery`](../02_motif_discovery/).

## Outputs

`download.py` in the repository root downloads the motif matches of each cell state (150 MB) into `data/motif_matches/{cell_state_idx}.tsv`, with columns `motif`, `cluster`, `cluster_name`, `peak_id`, `start`, `end` (0-based, exclusive), `revcomp`, `cwm_contrib`, `cwm_match`, and `pwm_prob`. `cluster` and `cluster_name` are empty for motifs that were not clustered, i.e. those outside the top 10 of their cell state.

Matches of several cell states can be loaded into a single table with `motif.load_matches(cell_states)`. Matches in new sequences can be found with `motif.find_matches()`, using the same criteria as `scan_motifs.py`.

## Running

```
usage: scan_motifs.py [-h] --cell-state CELL_STATE [--motifs-dir MOTIFS_DIR]
                      [--matches-dir MATCHES_DIR]
```

Scans the selected peaks of one cell state, given by name or index, for matches to each of the cell state's motifs, using the actual contributions in that cell state. For example, for adaxial cells (6-somite):

```shell
python interpretation/03_motif_scanning/scan_motifs.py --cell-state 91
```

A match requires a CWM similarity of at least the 0.2 quantile of the motif's seqlets, a total absolute contribution of at least the minimum of the motif's seqlets, and a mean PWM probability of at least 0.25.

Scanning runs on a single CPU core and takes about 15 to 30 minutes per cell state on an Intel Xeon Platinum CPU, with about 1.3 GB of memory. Cell states are independent, so we recommend processing them in parallel.

Rerunning the script reproduces the released results.
