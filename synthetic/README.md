# Synthetic enhancer analysis

Enhancer analysis based on DeepDanio-designed synthetic sequences. The sequence tables and the outputs of each step can be downloaded with [`download.py`](../download.py) in the repository root, so rerunning the steps is only needed to reproduce or modify them.

Steps are listed in the order they should be run. Scripts are run from the repository root, and save their outputs in `data/`. All steps require the pretrained model weights from [`model`](../model/).

1. [`01_de_novo_design`](./01_de_novo_design/): *de novo* design of sequences to maximize predicted accessibility in a target cell state and minimize it in the remaining states. Uses Fast SeqProp, with an optional penalty against one or more given motifs. GPU.
2. [`02_inactivate`](./02_inactivate/): introduce inactivating mutations to natural and synthetic sequences, one base at a time, using a greedy approach. GPU recommended.
3. [`03_analysis`](./03_analysis/): compute contribution scores of all natural and synthetic sequences and their inactivated versions, and generate prediction and motif plots. GPU recommended for the contribution scores.

## Sequences

Four tables in `data/synthetic/` hold the sequences that the analyses use:

- `synthetic_sequences.tsv`: 10 *de novo*-designed sequences. Selected by hand from designs in `data/synthetic/designs/` obtained via [`01_de_novo_design`](./01_de_novo_design/). The later steps use this table, not the full design results.
- `natural_sequences.tsv`: the `peak_id` of 9 experimentally tested natural enhancers.
- `synthetic_inactivated.tsv`, `natural_inactivated.tsv`: output of [`02_inactivate`](./02_inactivate/), containing every step of inactivation of the two sets above.
