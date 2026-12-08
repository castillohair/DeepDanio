# *De novo* sequence design

`design.py` designs DNA sequences predicted to be accessible in one target cell state and inaccessible in all others. Matches to a set of motifs can be penalized, giving sequences that reach the same target accessibility through a different regulatory grammar. Uses [Fast SeqProp](https://doi.org/10.1186/s12859-021-04437-5) and an ensemble of DeepDanio splits 1 and 2 as a design oracle, with DeepDanio split 0 held back and used to generate new "validation" predictions afterwards.

It requires the pretrained model weights from [`model/02_training`](../../model/02_training/), and the trimmed motif PWMs from [`interpretation/02_motif_discovery`](../../interpretation/02_motif_discovery/) if motifs are penalized.

## Outputs

Each run writes the following to `data/synthetic/designs/{config name}/`, named `{cell_state_idx}_{cell_state}_*`:

- `_seqs.fasta`: the designed sequences.
- `_preds_design.csv.gz`, `_preds_val.csv.gz`: predictions in all cell states, from the design ensemble and from the "validation" model split.
- `_run_metadata.json`: the configuration used, plus a run ID and the target cell state.
- `_train_history.png`: each loss component against iteration.
- `_seqs.png`, `_seq_bitmap.png`: sequence logos of up to 10 designs, and all designs as a bitmap colored by base.
- `_diversity.png`: edit distances between pairs of designs, and the distance of each design to its closest neighbor in 4-mer space.
- `_preds_design_box.png`, `_preds_val_box.png`: predictions across cell states, one box per cell state over the designed sequences, with the target in red.
- `_preds_design_trajectory.png`, `_preds_val_trajectory.png`: median predictions on the differentiation trajectory.

## Configuration

A design is described by a JSON file in [`configs/`](./configs/). The target cell state is a command line argument instead, so one config can be run against any number of cell states.

```json
{
    "name": "evl",
    "description": "EVL designs. Target cell state evl(50epi).",
    "model_ensemble_type": "average",
    "fsp_params": {
        "seq_length": 500,
        "n_seqs": 10,
        "target_weight": 1,
        "pwm_weight": 1,
        "entropy_weight": 0.001,
        "learning_rate": 0.001,
        "n_iter_max": 2500,
        "init_seed": 0,
        "early_stopping": false
    },
    "target_loss_params": {
        "target_weight": 1.0,
        "non_target_weight": 1.0,
        "non_target_reduction": "percentile",
        "non_target_percentile": 90
    },
    "pwm_loss_params": {
        "repeat_weight": 3.0,
        "penalized_motifs": []
    }
}
```

`name` names the output directory. `model_ensemble_type` is `average`, or `pessimistic` to take the minimum over the target cell state and the maximum over the rest across the ensembled models.

`fsp_params` is passed to `corefsp.design_seqs` verbatim, so any of its arguments can be set there. Its `target_weight` and `pwm_weight` scale the whole target and PWM losses, while the weights in the two blocks below scale the terms inside them.

The other two blocks are passed to `design.target_loss` and `design.pwm_loss`, so any argument of those functions can be set and anything left out takes its default:

- The target loss maximizes the target prediction, transformed with a square root so that raising an already high prediction gives diminishing returns, and minimizes the non-target predictions collapsed into one penalty. `non_target_reduction` is `percentile`, which chases only the highest non-targets, at `non_target_percentile`, or `mean`, which penalizes all of them equally. Higher percentiles give more specific sequences, at the cost of target activity.
- The PWM loss penalizes the same base at adjacent positions with weight `repeat_weight`, and matches to each motif in `penalized_motifs` with weight `match_weight`. Motifs are named `<cell state>:<motif ID>`, referring to the trimmed PWMs of that cell state, and their penalties add up.

## Running

```
usage: design.py [-h] --cell-state CELL_STATE [--output-dir OUTPUT_DIR] config_file
```

The cell state can be given by name or by index in `definitions.CELL_STATES`. The script does not run if the output FASTA file is already present.

To obtain the designs in the paper, run the following:

```shell
python synthetic/01_de_novo_design/design.py synthetic/01_de_novo_design/configs/evl.json --cell-state 'evl(50epi)'
python synthetic/01_de_novo_design/design.py synthetic/01_de_novo_design/configs/evl_penalize_grhl.json --cell-state 'evl(50epi)'
python synthetic/01_de_novo_design/design.py synthetic/01_de_novo_design/configs/ysl.json --cell-state 'ysl(shield)'
python synthetic/01_de_novo_design/design.py synthetic/01_de_novo_design/configs/ysl_penalize_mxtx2.json --cell-state 'ysl(shield)'
```

These write to `data/synthetic/designs/{config name}/`. Of the 40 designs of these four runs, 10 were chosen by hand for experimental testing and copied to `data/synthetic/synthetic_sequences.tsv`, which is used by later analysis steps. Due to small environment and hardware differences, different sequences will likely be obtained on reruns.
