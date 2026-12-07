# Sequence design

`design.py` designs DNA sequences predicted to be accessible in one target cell state and inaccessible in all others, using [Fast SeqProp](https://doi.org/10.1186/s12859-021-04437-5) to optimize a position probability matrix per sequence against the DeepDanio models. Matches to a set of motifs can be penalized, giving sequences that reach the same target accessibility through a different regulatory grammar.

It requires the pretrained model weights from [`model/02_training`](../model/02_training/), and the trimmed motif PWMs from [`interpretation/02_motif_discovery`](../interpretation/02_motif_discovery/) if motifs are penalized.

## Outputs

Each run writes the following to `data/designs/{config name}/`, named `{cell_state_idx}_{cell_state}_*`:

- `_seqs.fasta`: the designed sequences.
- `_preds_design.csv.gz`, `_preds_val.csv.gz`: predictions in all cell states, from the design ensemble and from the split held back from it.
- `_run_metadata.json`: the configuration used, plus a run ID and the target cell state.
- `_train_history.png`: each loss component against iteration.
- `_seqs.png`, `_seq_bitmap.png`: sequence logos of up to 10 designs, and all designs as a bitmap colored by base.
- `_diversity.png`: edit distances between pairs of designs, and the distance of each design to its closest neighbor in 4-mer space.
- `_preds_design_bar.png`, `_preds_val_bar.png`: predictions across cell states, with the target in red.
- `_preds_design_trajectory.png`, `_preds_val_trajectory.png`: median predictions on the differentiation trajectory.

## Configuration

A design is described by a JSON file in [`configs/`](./configs/). The target cell state is a command line argument instead, so one config can be run against any number of cell states.

```json
{
    "name": "evl",
    "description": "EVL designs. Target cell state evl(50epi).",
    "model_ensemble_type": "average",
    "fsp_params": {"seq_length": 500, "n_seqs": 10, "n_iter_max": 2500, "init_seed": 0},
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

`fsp_params` is passed to `corefsp.design_seqs` verbatim, so it holds the sequence length, how many sequences to design at once, the learning rate, the iteration cap, the initialization seed, and the early stopping settings. Its `target_weight` and `pwm_weight` scale the whole target and PWM losses, while the weights below scale the terms inside them.

The other two blocks are passed to `design.target_loss` and `design.pwm_loss`, so any argument of those functions can be set and anything left out takes its default:

- The target loss maximizes the target prediction, transformed with a square root so that raising an already high prediction gives diminishing returns, and minimizes the non-target predictions collapsed into one penalty. `non_target_reduction` is `percentile`, which chases only the highest non-targets, at `non_target_percentile`, or `mean`, which penalizes all of them equally. Higher percentiles give more specific sequences, at the cost of target activity.
- The PWM loss penalizes the same base at adjacent positions with weight `repeat_weight`, and matches to each motif in `penalized_motifs` with weight `match_weight`. Motifs are named `<cell state>:<motif ID>`, referring to the trimmed PWMs of that cell state, and their penalties add up.

## Running

```
usage: design.py [-h] --cell-state CELL_STATE [--output-dir OUTPUT_DIR] config_file
```

For example, the EVL designs with the GRHL motif penalized:

```shell
python design/design.py design/configs/evl_penalize_grhl.json --cell-state 'evl(50epi)'
```

The cell state can be given by name or by index in `definitions.CELL_STATES`. The output FASTA is written once everything else is in place, and a run that finds it there does nothing, so an interrupted batch can be restarted with the same commands.

All sequences of a run are designed together in one batch, and runs are independent, so we recommend running targets in parallel on separate GPUs.

## Configurations of the published designs

| Config | Target cell state | Figure |
| --- | --- | --- |
| [`evl.json`](./configs/evl.json) | `evl(50epi)` | 2 |
| [`evl_penalize_grhl.json`](./configs/evl_penalize_grhl.json) | `evl(50epi)` | 2 |
| [`ysl.json`](./configs/ysl.json) | `ysl(shield)` | 2 |
| [`ysl_penalize_mxtx2.json`](./configs/ysl_penalize_mxtx2.json) | `ysl(shield)` | 2 |

These configurations hold the parameters the published sequences were designed with, against the same model weights. Rerunning them here repeats those design tasks without regenerating those sequences: on an A10G GPU, a rerun of `evl.json` matched the published designs no more closely than two published designs match each other, while reaching the same predicted accessibility (4.06 against 4.03) and specificity (4.57 against 4.49), with the mean prediction profile across cell states correlating at r = 0.9995. The published sequences are distributed as data.

Regenerating them exactly needs the environment they were designed in, which is older than this one: TensorFlow 2.10 with TF32 enabled, on an NVIDIA A10G. The optimization is bit-reproducible within an environment and diverges between any two, so the sequences are a property of the software stack as much as of the design task.
