"""
Compute contribution scores of the natural and synthetic enhancers.

    python synthetic/03_analysis/calculate_contributions.py

Each sequence is interpreted twice, as given and after all its inactivating
mutations, with the ensemble of the models of all chromosome splits and
dinucleotide-shuffled references. Contributions are computed in every
requested cell state, which by default are the target cell states of the two
sequence sets.

Requires the model weights, the two sequence tables, and the two tables of
inactivating mutations. The output HDF5 file has datasets 'name', 'set',
'kind', 'sequence', 'cell_state', and 'contributions', the last with shape
(n_seqs, n_cell_states, seq_length, 4). Contributions are hypothetical, so
multiplying them by the one-hot sequence gives the actual ones.

"""
import argparse
from pathlib import Path

import h5py
import numpy
import pandas

from deepdanio import definitions, interpret, model, sequence

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--cell-states',
        type=str,
        nargs='+',
        help="Cell states to compute contributions in. Default: the target cell states "
        "of the sequence tables.",
    )
    parser.add_argument(
        '--ref-seed',
        type=int,
        default=interpret.REF_SEED,
        help="Random seed for the dinucleotide-shuffled references. "
        f"Default: {interpret.REF_SEED}.",
    )
    parser.add_argument(
        '--n-refs',
        type=int,
        default=interpret.N_REFS,
        help=f"References per sequence. Default: {interpret.N_REFS}.",
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=definitions.SYNTHETIC_CONTRIBUTIONS_PATH,
        help="Output HDF5 file. Default: data/synthetic/synthetic_contributions.h5.",
    )
    args = parser.parse_args()

    # Sequences as given and after all their inactivating mutations. The
    # inactivation tables hold both, as their first and last iteration.
    rows = []
    for set_name in ['natural', 'synthetic']:
        mutations_df = pandas.read_csv(
            definitions.SYNTHETIC_DIR / f'{set_name}_inactivated.tsv', sep='\t',
        )
        for name, seq_df in mutations_df.groupby('name', sort=False):
            seq_df = seq_df.sort_values('iteration')
            rows.append((name, set_name, 'wt', seq_df.iloc[0]['sequence']))
            rows.append((name, set_name, 'inactivated', seq_df.iloc[-1]['sequence']))
    seqs_df = pandas.DataFrame(rows, columns=['name', 'set', 'kind', 'sequence'])

    cell_states = args.cell_states
    if cell_states is None:
        cell_states = sorted({
            target
            for set_name in ['natural', 'synthetic']
            for target in pandas.read_csv(
                definitions.SYNTHETIC_DIR / f'{set_name}_sequences.tsv', sep='\t',
            )['target_cell_state']
        })
    for cell_state in cell_states:
        if cell_state not in definitions.CELL_STATES:
            parser.error(f"Unknown cell state '{cell_state}'.")

    print(f"{len(seqs_df)} sequences, cell states {cell_states}")

    # Interpretation model: an ensemble of all splits
    print(f"Loading models of splits {definitions.DEEPDANIO_SPLITS}...")
    model_interpret = model.make_model_ensemble(
        [str(definitions.DEEPDANIO_MODEL_PATHS[split]) for split in definitions.DEEPDANIO_SPLITS],
    )

    seqs_onehot = sequence.one_hot_encode(seqs_df['sequence'].tolist())
    contributions = numpy.stack([
        interpret.compute_contributions(
            model_interpret,
            seqs_onehot,
            definitions.CELL_STATES.index(cell_state),
            ref_seed=args.ref_seed,
            n_refs=args.n_refs,
            progress_message=10,
        )
        for cell_state in cell_states
    ], axis=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, 'w') as f:
        for column in ['name', 'set', 'kind', 'sequence']:
            f.create_dataset(column, data=seqs_df[column].to_numpy().astype('S'))
        f.create_dataset('cell_state', data=numpy.array(cell_states, dtype='S'))
        f.create_dataset('contributions', data=contributions.astype('float32'))
        f.attrs['ref_seed'] = args.ref_seed
        f.attrs['n_refs'] = args.n_refs

    print(f"Contributions with shape {contributions.shape} saved to {args.output}.")
