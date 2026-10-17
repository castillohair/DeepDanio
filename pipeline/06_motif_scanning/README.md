# Motif scanning

`scan_motifs.py` finds matches to the discovered motifs in the selected peaks of each cell state. It requires the processed training data, the selected peaks and contributions from [`04_contributions`](../04_contributions/), and the motifs and seqlets from [`05_motif_discovery`](../05_motif_discovery/).

## Precomputed results

`download.py` in the repository root downloads the motif matches of each cell state (150 MB) into `data/motifs/{cell_state_idx}/motif_matches.tsv`, with the same columns as the seqlets table: `motif`, `peak_id`, `start`, `end` (0-based, exclusive), `revcomp`, `cwm_contrib`, `cwm_match`, and `pwm_prob`.

## Reproducing results

```
usage: scan_motifs.py [-h] --cell-state CELL_STATE [--motifs-dir MOTIFS_DIR]
```

Scans the selected peaks of one cell state, given by name or index, for matches to each of the cell state's motifs, using the actual contributions in that cell state. For example, for adaxial cells (6-somite):

```shell
python pipeline/06_motif_scanning/scan_motifs.py --cell-state 91
```

A match requires a CWM similarity of at least the 0.2 quantile of the motif's seqlets, a total absolute contribution of at least the minimum of the motif's seqlets, and a mean PWM probability of at least 0.25.

Scanning runs on a single CPU core and takes about 15 to 30 minutes per cell state on an Intel Xeon Platinum CPU, with about 1.3 GB of memory. Cell states are independent, so we recommend processing them in parallel.

Rerunning the script reproduces the released results.
