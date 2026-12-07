"""
Predict accessibility in all cell states with the model of one chromosome
split, or with the ensemble of several.

Sequences to predict are given by --input as one of:
- A FASTA file. All sequences must be SEQ_LENGTH long.
- A text file with IDs of peaks or negative regions in the processed training
  data, one per line.
- split_{i}_{val|test}: the peaks and negative regions on the validation or
  test chromosomes of split i.
- all_peaks: all peaks in the processed training data.

Requires the model weights and, except for FASTA inputs, the processed
training data. The output HDF5 file has datasets 'id', with sequence names or
region IDs, and 'pred' (n_seqs, n_cell_states).

"""
import argparse
import json
import re
from pathlib import Path

import Bio.SeqIO
import h5py
import pandas
import tensorflow

from deepdanio import data, definitions, model, sequence

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help="FASTA file, text file with region IDs, split_{i}_{val|test}, or all_peaks.",
    )
    parser.add_argument(
        '--splits',
        type=int,
        nargs='+',
        choices=definitions.DEEPDANIO_SPLITS,
        help="Splits whose models are used, averaging predictions if several. "
        "Default: i for --input split_{i}_{val|test}, all splits otherwise.",
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help="Output HDF5 file.",
    )
    parser.add_argument(
        '--tf32',
        action='store_true',
        help="Use TensorFloat-32 on supported GPUs. Faster, but less precise.",
    )
    args = parser.parse_args()

    tensorflow.config.experimental.enable_tensor_float_32_execution(args.tf32)

    # Load sequences
    split_match = re.fullmatch(r'split_(\d+)_(val|test)', args.input)
    if split_match:
        split, subset = int(split_match[1]), split_match[2]
        if split not in definitions.DEEPDANIO_SPLITS:
            parser.error(f"Split {split} not in {definitions.DEEPDANIO_SPLITS}.")
        with open(definitions.CHR_SPLITS_PATH) as f:
            chroms = json.load(f)[split][subset]
        regions_df = pandas.concat([data.load_training_data('peaks')[0], data.load_training_data('negatives')[0]])
        regions_df = regions_df[regions_df['chr'].isin(chroms)]
        ids, seqs = regions_df.index.tolist(), regions_df['sequence'].tolist()
        if args.splits is None:
            args.splits = [split]
    elif args.input == 'all_peaks':
        peaks_df, _ = data.load_training_data('peaks')
        ids, seqs = peaks_df.index.tolist(), peaks_df['sequence'].tolist()
    else:
        with open(args.input) as f:
            is_fasta = f.read(1) == '>'
        if is_fasta:
            records = list(Bio.SeqIO.parse(args.input, 'fasta'))
            ids, seqs = [r.id for r in records], [str(r.seq) for r in records]
        else:
            with open(args.input) as f:
                ids = [line.strip() for line in f if line.strip()]
            regions_df = pandas.concat([data.load_training_data('peaks')[0], data.load_training_data('negatives')[0]])
            missing_ids = set(ids) - set(regions_df.index)
            if missing_ids:
                raise ValueError(f"{len(missing_ids):,} IDs not found in the training data, e.g. {next(iter(missing_ids))}.")
            seqs = regions_df.loc[ids, 'sequence'].tolist()

    wrong_length = [i for i, s in zip(ids, seqs) if len(s) != definitions.SEQ_LENGTH]
    if wrong_length:
        raise ValueError(
            f"{len(wrong_length):,} sequences are not {definitions.SEQ_LENGTH} bp long, e.g. {wrong_length[0]}."
        )

    # Predict
    if args.splits is None:
        args.splits = definitions.DEEPDANIO_SPLITS
    print(f"Loading model of splits {args.splits}...")
    if len(args.splits) == 1:
        keras_model = model.load_model(definitions.DEEPDANIO_MODEL_PATHS[args.splits[0]])
    else:
        keras_model = model.make_model_ensemble([str(definitions.DEEPDANIO_MODEL_PATHS[s]) for s in args.splits])
    print(f"Predicting {len(seqs):,} sequences...")
    pred = keras_model.predict(sequence.one_hot_encode(seqs), batch_size=256, verbose=2)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, 'w') as f:
        f.create_dataset('id', data=ids, dtype=h5py.string_dtype())
        f.create_dataset('pred', data=pred.astype('float32'), compression='gzip')
    print(f"Predictions saved to {output_path}.")
