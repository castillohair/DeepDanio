# Motif discovery

This step discovers motifs from the contribution scores of cell state-specific peaks:

1. Motif discovery: in each cell state, TF-MoDISco finds motifs in the hypothetical contributions of the cell state's selected peaks. Motifs are trimmed, and their seqlets are mapped to positions in the peaks.
2. Motif clustering: the top 10 motifs of each cell state by number of seqlets are clustered across cell states by PWM similarity. Clusters were named manually, by similarity to known transcription factor motifs.

## Precomputed results

`download.py` in the repository root downloads the following into `data/motifs/`:

- Motifs, seqlets, motif clusters, and cluster names (110 MB):
  - `00/` to `94/`: one folder per cell state, named by its index in `definitions.CELL_STATES`, with trimmed CWMs and PWMs (`cwm_trimmed.meme`, `pwm_trimmed.meme`), and a table of seqlets (`seqlets.tsv`). Motif IDs have the format `{pos/neg}_patterns_pattern_{idx}`, with patterns numbered by decreasing number of seqlets. The seqlets table has columns `motif`, `peak_id`, `start`, `end` (0-based, exclusive), `revcomp`, `cwm_contrib`, `cwm_match`, and `pwm_prob`.
  - `clustering/`: matrix-clustering inputs and results, the cluster of each motif (`motif_clusters.tsv`), and the consensus PWM of each cluster (`cluster_pwms.meme`).
  - `motif_cluster_names.tsv`: manually assigned name of each motif cluster. Names apply only to the released clustering, since rerunning matrix-clustering with different software versions or settings can change cluster numbering and membership.
- TF-MoDISco results (1.1 GB): `modisco_results.h5` in each cell state's folder. Only needed to rerun motif extraction without TF-MoDISco.

## Reproducing results

Scripts are run in the following order, from the repository root. They require the processed training data, and the selected peaks and hypothetical contributions from [`04_contributions`](../04_contributions/).

### Motif discovery

```
usage: find_motifs.py [-h] --cell-state CELL_STATE [--motifs-dir MOTIFS_DIR]
```

Runs TF-MoDISco on one cell state, given by name or index, and extracts trimmed motifs and seqlets. For example, for adaxial cells (6-somite):

```shell
python pipeline/05_motif_discovery/find_motifs.py --cell-state 91
```

This requires the selected peaks. TF-MoDISco is skipped if `modisco_results.h5` is already present in the cell state's folder. Otherwise, it also requires the cell state's hypothetical contributions, which only need to include the cell state's own selected peaks (`compute_contributions.py --cell-state-peaks-only`).

TF-MoDISco takes 30 to 60 minutes per cell state with 4 threads on an Intel Xeon Platinum CPU, and needs about 2 GB of memory. Motif extraction runs on a single CPU core and takes a few minutes. Cell states are independent, so we recommend processing them in parallel.

Rerunning the script reproduces the released results.

### Motif clustering

```
usage: cluster_motifs.py [-h] [--motifs-dir MOTIFS_DIR]
                         [--clustering-dir CLUSTERING_DIR]
                         [--matrix-clustering MATRIX_CLUSTERING]
                         [--n-threads N_THREADS]
```

Selects the top 10 motifs of each cell state and clusters them with [matrix-clustering](https://github.com/jaimicore/matrix-clustering_stand-alone) from RSAT, using complete linkage and a normalized correlation threshold of 0.55. Results are saved in `data/motifs/clustering/`.

matrix-clustering requires R. The released clustering can be reproduced exactly with R 4.5.3 and matrix-clustering commit `a749c3f`; commits before February 22, 2024 give different clusters. To install it:

```shell
git clone https://github.com/jaimicore/matrix-clustering_stand-alone
cd matrix-clustering_stand-alone
git checkout a749c3f
cd compare-matrices-quick
make
```

Then install the required R packages from R:

```R
install.packages(c(
    "dplyr", "data.table", "furrr", "optparse", "purrr", "rcartocolor", "reshape2", "this.path", "tidyr",
    "dendsort", "ggplot2", "ggseqlogo", "RColorBrewer", "ape", "RJSONIO", "rjson", "circlize", "flexclust",
    "htmlwidgets", "plotly", "svglite", "jsonlite", "BiocManager"
))
BiocManager::install(c("universalmotif", "ComplexHeatmap"))
```

Depending on the Linux environment, some R packages may require the following system libraries to compile: libcurl, OpenSSL, libuv, fontconfig, FreeType, HarfBuzz, FriBidi, and libpng. On Ubuntu, [Posit Package Manager](https://packagemanager.posit.co/) provides precompiled R packages, which install much faster. Then run:

```shell
python pipeline/05_motif_discovery/cluster_motifs.py --matrix-clustering path/to/matrix-clustering_stand-alone/matrix-clustering.R
```

matrix-clustering must be run with one thread (the default `--n-threads 1`), as it fails with more threads with current R package versions. It takes about 15 minutes. Without `--matrix-clustering`, the script writes the matrix-clustering inputs and prints the command to run it, so that clustering can be done on another machine. Once the results are copied to `data/motifs/clustering/`, rerunning the script processes them.
