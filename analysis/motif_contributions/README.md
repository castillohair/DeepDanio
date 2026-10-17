# Motif contributions

[`motif_contributions.ipynb`](./motif_contributions.ipynb) quantifies how much motif matches in the selected peaks of each cell state contribute to predicted accessibility in all cell states, summarized along each of the 29 differentiation paths.

It requires the selected peaks, contributions, motifs, seqlets, motif clusters, and motif matches from [`pipeline`](../../pipeline/) steps 4 to 6, either recomputed or downloaded with `download.py` in the repository root.

The notebook calculates the contribution of each match to the top 5 positive motifs of each cell state in all cell states, and summarizes them per motif and per motif cluster along each differentiation path, as means and 90th percentiles. It saves the following in `analysis/motif_contributions/results/`:

- `<path>/{motif,cluster}_{mean,quantile}.tsv`: summaries of each differentiation path, with motifs or clusters as rows and cell states as columns, and heatmaps of the path's cell states.
- `ysl/cluster_mean_trajectories/`: mean contribution of each motif cluster on the differentiation trajectory.
- `cluster_logos/`: consensus PWM of each motif cluster.

Match contributions take about 1 minute to calculate, and are cached in `analysis/motif_contributions/match_contributions.h5`.
