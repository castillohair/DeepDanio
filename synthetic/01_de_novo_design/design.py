"""
Design sequences accessible in one target cell state with Fast SeqProp.

    python synthetic/01_de_novo_design/design.py synthetic/01_de_novo_design/configs/evl.json --cell-state 'evl(50epi)'

The config file holds everything but the target cell state, so one config can
be run against any number of cell states:

    {
      "name": "evl",
      "description": "...",
      "model_ensemble_type": "average",
      "fsp_params": {"seq_length": 500, "n_seqs": 10, ...},
      "target_loss_params": {"target_weight": 1.0, "non_target_weight": 1.0,
                             "non_target_reduction": "percentile",
                             "non_target_percentile": 90},
      "pwm_loss_params": {"repeat_weight": 3.0, "penalized_motifs": []}
    }

'model_ensemble_type' is 'average', or 'pessimistic' to take the most
conservative view of each cell state across the ensembled models.

'fsp_params' is passed to corefsp.design_seqs verbatim. Its 'target_weight'
and 'pwm_weight' scale the whole target and PWM losses, while the weights in
the two blocks below scale the terms inside them.

'target_loss_params' and 'pwm_loss_params' are passed to design.target_loss
and design.pwm_loss, so any argument of those functions can be set there.
Motifs to penalize are named '<cell state>:<motif ID>', referring to the
trimmed PWMs of that cell state.

Requires the model weights, and the trimmed motif PWMs if motifs are
penalized. Outputs are written to '{output_dir}/{cell_state_idx}_{cell_state}_*':
the designed sequences, the predictions of the design and validation models,
the run metadata in the shape of the config, and diagnostic plots.

"""
import argparse
import datetime
import functools
import json
from pathlib import Path

import corefsp
import matplotlib
import numpy
import pandas
from matplotlib import pyplot

from deepdanio import definitions, design, model, motif, plot, sequence

matplotlib.rcParams['savefig.dpi'] = 150
matplotlib.rcParams['savefig.bbox'] = 'tight'

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        'config_file',
        type=Path,
        help="JSON file with the Fast SeqProp parameters, loss coefficients, and ensemble type.",
    )
    parser.add_argument(
        '--cell-state',
        type=str,
        required=True,
        help="Target cell state name or index.",
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        help="Output directory. Default: data/synthetic/designs/{config name}.",
    )
    args = parser.parse_args()

    with open(args.config_file) as f:
        config = json.load(f)
    fsp_params = config['fsp_params']

    cell_state_idx = (
        int(args.cell_state) if args.cell_state.isdigit()
        else definitions.CELL_STATES.index(args.cell_state)
    )
    cell_state = definitions.CELL_STATES[cell_state_idx]
    print(f"Cell state {cell_state_idx}: {cell_state}")

    output_dir = args.output_dir or definitions.DESIGNS_DIR / config['name']
    output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = f"{cell_state_idx}_{design.sanitize_cell_state(cell_state)}"
    seqs_path = output_dir / f'{output_stem}_seqs.fasta'
    if seqs_path.exists():
        print(f"Sequences already designed in {seqs_path}. Skipping.")
        raise SystemExit

    # Design model: an ensemble of all splits but one
    print(f"Loading models of splits {definitions.DESIGN_SPLITS}...")
    if config['model_ensemble_type'] == 'pessimistic':
        # Minimum over the target being maximized, maximum over the rest
        model_design = model.make_model_ensemble(
            [str(definitions.DEEPDANIO_MODEL_PATHS[split]) for split in definitions.DESIGN_SPLITS],
            min_output_idx=[cell_state_idx],
            max_output_idx=[i for i in range(len(definitions.CELL_STATES)) if i != cell_state_idx],
        )
    elif config['model_ensemble_type'] == 'average':
        model_design = model.make_model_ensemble(
            [str(definitions.DEEPDANIO_MODEL_PATHS[split]) for split in definitions.DESIGN_SPLITS],
        )
    else:
        raise ValueError(f"Unknown model_ensemble_type '{config['model_ensemble_type']}'.")

    # Trimmed PWMs of the motifs to penalize
    pwm_loss_params = dict(config['pwm_loss_params'])
    penalized_motifs = []
    for motif_ref in pwm_loss_params.get('penalized_motifs', []):
        motif_cell_state, motif_id = motif_ref.rsplit(':', 1)
        motif_dir = definitions.MOTIFS_DIR / definitions.MOTIFS_CELL_STATE_DIR_NAME.format(
            cell_state_idx=definitions.CELL_STATES.index(motif_cell_state),
        )
        penalized_motifs.append(motif.load_meme(motif_dir / definitions.PWM_NAME)[motif_id])
        print(f"Penalizing {motif_ref}, {len(penalized_motifs[-1])} bp")
    pwm_loss_params['penalized_motifs'] = penalized_motifs

    # The config as given, plus what identifies this invocation
    run_metadata = {
        'run_id': datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'),
        'target_idx': cell_state_idx,
        'target_cell_state': cell_state,
        **config,
    }
    with open(output_dir / f'{output_stem}_run_metadata.json', 'w') as f:
        json.dump(run_metadata, f, indent=4)

    # Design
    print(f"Designing {fsp_params['n_seqs']} sequences...")
    seqs_onehot, preds_design, train_history = corefsp.design_seqs(
        model_design,
        target_loss_func=functools.partial(
            design.target_loss,
            target_idx=cell_state_idx,
            **config['target_loss_params'],
        ),
        pwm_loss_func=functools.partial(design.pwm_loss, **pwm_loss_params),
        **fsp_params,
    )

    seqs = sequence.one_hot_decode(seqs_onehot)
    seq_ids = [f'{output_stem}_seq_{i}' for i in range(len(seqs))]

    # Predictions of the design ensemble, and of the split held back from it
    print(f"Predicting with the model of split {definitions.DESIGN_VAL_SPLIT}...")
    model_val = model.load_model(definitions.DEEPDANIO_MODEL_PATHS[definitions.DESIGN_VAL_SPLIT])
    preds = {'design': preds_design, 'val': model_val.predict(seqs_onehot, verbose=0)}
    preds_df = {}
    for model_name, pred in preds.items():
        preds_df[model_name] = pandas.DataFrame(pred, index=seq_ids, columns=definitions.CELL_STATES)
        preds_df[model_name].index.name = 'seq_id'
        preds_df[model_name].insert(0, 'seq', seqs)
        preds_df[model_name].to_csv(output_dir / f'{output_stem}_preds_{model_name}.csv.gz')

    # Plots
    print("Plotting...")

    fig = plot.loss_curves(train_history)
    fig.savefig(output_dir / f'{output_stem}_train_history.png')
    pyplot.close(fig)

    ax = plot.sequence_bitmap(seqs_onehot)
    ax.figure.savefig(output_dir / f'{output_stem}_seq_bitmap.png')
    pyplot.close(ax.figure)

    fig = plot.sequence_logos(seqs, n_seqs=10)
    fig.savefig(output_dir / f'{output_stem}_seqs.png')
    pyplot.close(fig)

    # Sequence diversity, as distances between pairs of designs. The pairing
    # is seeded, so that the same sequences always give the same plot.
    fig, axes = pyplot.subplots(1, 2, figsize=(7, 3.5))
    for ax, distances, label, ylim in [
        (axes[0], sequence.paired_edit_distances(seqs, random_seed=0), 'Edit distance / nucleotide', (0, 1)),
        (axes[1], sequence.min_nmer_distances(seqs, nmer=4), 'Minimum 4-mer distance', (0, 0.25)),
    ]:
        ax.violinplot(distances)
        ax.set_xticks([])
        ax.set_ylim(ylim)
        ax.set_ylabel(f'{label}\n{numpy.mean(distances):.3f} +/- {numpy.std(distances):.3f}')
    fig.tight_layout()
    fig.savefig(output_dir / f'{output_stem}_diversity.png')
    pyplot.close(fig)

    # Predictions across cell states, with the target cell state in red
    cell_state_colors = {c: 'lightgray' for c in definitions.CELL_STATES}
    cell_state_colors[cell_state] = 'tab:red'
    for model_name, label in [('design', 'Design model'), ('val', 'Validation model')]:
        ax = plot.box(
            preds_df[model_name][definitions.CELL_STATES].values,
            cell_state_colors=cell_state_colors,
        )
        ax.set_ylabel(f'$log_{{10}}$ accessibility prediction\n{label}')
        ax.figure.savefig(output_dir / f'{output_stem}_preds_{model_name}_box.png')
        pyplot.close(ax.figure)

        ax = plot.trajectory(
            preds_df[model_name][definitions.CELL_STATES].median(),
            colorbar=True,
            colorbar_label='$log_{10}$ accessibility prediction',
            cell_state_labels='final',
        )
        ax.set_title(f'{label}, median of {len(seqs)} designs')
        ax.figure.savefig(output_dir / f'{output_stem}_preds_{model_name}_trajectory.png')
        pyplot.close(ax.figure)

    # Written last, so that its presence means the run finished
    sequence.save_fasta(dict(zip(seq_ids, seqs)), seqs_path)

    print(f"Designs saved to {output_dir}.")
