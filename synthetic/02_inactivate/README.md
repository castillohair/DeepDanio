# Inactivating mutations

`inactivate.py` adds inactivating mutations to a sequence, one base at a time. At each iteration it predicts every single-base mutant of the current sequence and keeps the mutation that most lowers the score, which is the highest prediction across all 95 cell states. A mutation therefore has to lower accessibility everywhere to be kept. It requires the pretrained model weights, and the processed training data for tables of peak IDs. A GPU is highly recommended.

Mutations are added to a sequence until one of three things happens: the score falls below `--target-score`, no mutation lowers it further, or `--max-iter` mutations are made.

## Outputs

Each run writes one TSV file with a row per sequence per iteration, and the following columns:

- `name`: the name of the sequence in the input table.
- `iteration`: the number of mutations made. Row 0 of a sequence is the sequence as given.
- `position`: the base mutated at this iteration, counted from 0. Empty in row 0.
- `sequence`: the sequence after this mutation.
- `design_pred_*`, `val_pred_*`: predictions in all 95 cell states, from the design ensemble that selects the mutations and from the split held back from it.

## Running

```
usage: inactivate.py [-h] --target-score TARGET_SCORE --max-iter MAX_ITER
                     [--output OUTPUT]
                     table_file
```

- `table_file`: TSV file with a `name` column and the sequences as either a `sequence` column or a `peak_id` column, which is read from the processed training data.
- `--target-score`: stop mutating a sequence once its highest prediction across cell states falls below this value.
- `--max-iter`: largest number of mutations to add to a sequence.
- `--output`: output TSV file. Defaults to `data/synthetic/{table name}_inactivated.tsv`, dropping a trailing `_sequences` from the table name.

The script does not run if the output file is already present.

To obtain the inactivated sequences in the paper, run the following:

```shell
python synthetic/02_inactivate/inactivate.py data/synthetic/synthetic_sequences.tsv --target-score -0.5 --max-iter 50
python synthetic/02_inactivate/inactivate.py data/synthetic/natural_sequences.tsv --target-score -0.25 --max-iter 10
```

These write `data/synthetic/synthetic_inactivated.tsv` and `data/synthetic/natural_inactivated.tsv`. A lower score and more iterations were used for the synthetic sequences compared to the natural ones, because synthetic sequences start from a much higher prediction. Due to small environment and hardware differences, reruns may result in slightly different sequences.
