"""
Add inactivating mutations to sequences, one base at a time.

    python synthetic/02_inactivate/inactivate.py data/synthetic/synthetic_sequences.tsv --target-score -0.5 --max-iter 50

At each iteration every single-base mutant of the current sequence is predicted
with the design ensemble, and the mutation that most lowers the highest
prediction across cell states is kept. Mutations are added until that
prediction falls below --target-score, no mutation lowers it further, or
--max-iter mutations are made. The target cell state of a sequence is not
used, because the score is the highest prediction across all cell states.

The input table has a 'name' column and the sequences as either a 'sequence'
column or a 'peak_id' column, which is read from the processed training data.

Requires the model weights, and the processed training data for tables with
peak IDs. The output table has one row per sequence per iteration, with
columns 'name', 'iteration', 'position', and 'sequence', plus the predictions
of the design ensemble and of the split held back from it in all cell states.
Row 0 of a sequence is the sequence as given, with no position.

"""
import argparse
from pathlib import Path

import pandas

from deepdanio import data, definitions, model, sequence

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        'table_file',
        type=Path,
        help="TSV file with columns 'name' and either 'sequence' or 'peak_id'.",
    )
    parser.add_argument(
        '--target-score',
        type=float,
        required=True,
        help="Stop mutating a sequence once its highest prediction across cell states "
        "falls below this value.",
    )
    parser.add_argument(
        '--max-iter',
        type=int,
        required=True,
        help="Largest number of mutations to add to a sequence.",
    )
    parser.add_argument(
        '--output',
        type=Path,
        help="Output TSV file. Default: data/synthetic/{table name}_inactivated.tsv, with a "
        "trailing '_sequences' dropped from the table name.",
    )
    args = parser.parse_args()

    table_name = args.table_file.stem.removesuffix('_sequences')
    output_path = args.output or (
        definitions.SYNTHETIC_DIR / f'{table_name}_inactivated.tsv'
    )
    if output_path.exists():
        print(f"Sequences already mutated in {output_path}. Skipping.")
        raise SystemExit
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Sequences to mutate, given directly or as peaks of the training data
    table_df = pandas.read_csv(args.table_file, sep='\t')
    if 'sequence' in table_df:
        seqs = table_df['sequence'].tolist()
    elif 'peak_id' in table_df:
        peaks_df = data.load_training_data('peaks')[0]
        seqs = peaks_df.loc[table_df['peak_id'], 'sequence'].tolist()
    else:
        parser.error(f"{args.table_file} has neither a 'sequence' nor a 'peak_id' column.")
    print(f"Mutating {len(seqs)} sequences from {args.table_file}.")

    # Design ensemble, scored against the split held back from it
    print(f"Loading models of splits {definitions.DESIGN_SPLITS}...")
    model_design = model.make_model_ensemble(
        [str(definitions.DEEPDANIO_MODEL_PATHS[split]) for split in definitions.DESIGN_SPLITS],
    )
    model_val = model.load_model(definitions.DEEPDANIO_MODEL_PATHS[definitions.DESIGN_VAL_SPLIT])

    results_df = []
    for name, seq in zip(table_df['name'], seqs):
        print(f"Mutating {name}...")

        # The sequence as given, which is row 0 of its results
        iterations = [0]
        positions = [None]
        mutated_seqs = [seq]
        preds_design = [model_design.predict(sequence.one_hot_encode([seq]), verbose=0)[0]]
        preds_val = [model_val.predict(sequence.one_hot_encode([seq]), verbose=0)[0]]
        print(f"  score {preds_design[0].max():.3f}")

        for iteration in range(1, args.max_iter + 1):
            # Every sequence one base away from the current one
            seq_best = mutated_seqs[-1]
            mutant_seqs = []
            mutant_positions = []
            for position in range(len(seq_best)):
                for base in 'ACGT':
                    if seq_best[position] != base:
                        mutant_seqs.append(seq_best[:position] + base + seq_best[position + 1:])
                        mutant_positions.append(position)

            # The mutation that lowers the highest prediction the most. The
            # current sequence is predicted on its own, and the default batch
            # size is kept, because both change the predictions in their last
            # bits and so which of two close mutations is chosen.
            score = model_design.predict(sequence.one_hot_encode([seq_best]), verbose=0)[0].max()
            mutant_preds = model_design.predict(sequence.one_hot_encode(mutant_seqs), verbose=0)
            mutant_scores = mutant_preds.max(axis=1)
            best = mutant_scores.argmin()
            if mutant_scores[best] >= score:
                print(f"  iteration {iteration}: no mutation lowers the score. Stopping.")
                break

            score = mutant_scores[best]
            iterations.append(iteration)
            positions.append(mutant_positions[best])
            mutated_seqs.append(mutant_seqs[best])
            preds_design.append(mutant_preds[best])
            preds_val.append(
                model_val.predict(sequence.one_hot_encode([mutant_seqs[best]]), verbose=0)[0]
            )
            print(f"  iteration {iteration}: position {mutant_positions[best]}, score {score:.3f}")
            if score < args.target_score:
                print(f"  score is below {args.target_score}. Stopping.")
                break

        seq_results_df = pandas.DataFrame({
            'name': name,
            'iteration': iterations,
            'position': positions,
            'sequence': mutated_seqs,
        })
        for model_name, preds in [('design', preds_design), ('val', preds_val)]:
            preds_df = pandas.DataFrame(
                preds,
                columns=[f'{model_name}_pred_{c}' for c in definitions.CELL_STATES],
            )
            seq_results_df = pandas.concat([seq_results_df, preds_df], axis=1)
        results_df.append(seq_results_df)

    results_df = pandas.concat(results_df, ignore_index=True)
    results_df['position'] = results_df['position'].astype('Int64')
    results_df.to_csv(output_path, sep='\t', index=False)

    print(f"{len(results_df)} sequences saved to {output_path}.")
