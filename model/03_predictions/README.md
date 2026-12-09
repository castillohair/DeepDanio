# Predictions

`predict.py` predicts accessibility in all 95 cell states with the model of one chromosome split, or with the ensemble of several. It requires the pretrained model weights and, except for FASTA inputs, the processed training data.

## Outputs

Each run produces an HDF5 file with datasets `id` (sequence names or region IDs) and `pred` with shape (n_seqs, 95). Columns follow the order of `definitions.CELL_STATES`. The following can be downloaded with `download.py` in the repository root:

- `data/predictions/ensemble_predictions.h5` (180 MB): ensemble predictions of all 444,653 peaks. Used to select peaks in [`interpretation/01_contributions`](../../interpretation/01_contributions/).
- `data/predictions/split_{i}_{val,test}.h5` (130 MB in total): predictions of each split model on the peaks and negative regions of its validation and test chromosomes. Used in [`performance_analysis.ipynb`](../performance_analysis.ipynb).

## Running

```
usage: predict.py [-h] --input INPUT [--splits {0,1,2} [{0,1,2} ...]] --output
                  OUTPUT [--tf32]
```

- `--input`: sequences to predict, as one of:
  - A FASTA file. All sequences must be 500 bp long.
  - A text file with IDs of peaks or negative regions in the processed training data, one per line.
  - `split_{i}_{val|test}`: the peaks and negative regions on the validation or test chromosomes of split `i`.
  - `all_peaks`: all peaks in the processed training data.
- `--splits`: splits whose models are used, averaging predictions if several. Defaults to `i` for `split_{i}_{val|test}` inputs, and to all splits otherwise.
- `--output`: output HDF5 file.
- `--tf32`: use TensorFloat-32 on GPUs that support it. This is faster but less precise, and can slightly change the results that depend on predictions. By default, predictions use full float32 precision.

### Ensemble predictions on all peaks

```shell
python model/03_predictions/predict.py --input all_peaks --output data/predictions/ensemble_predictions.h5
```

This takes about 25 minutes on an NVIDIA A10G GPU.

### Held-out predictions

```shell
for split in 0 1 2; do
    for subset in val test; do
        python model/03_predictions/predict.py --input split_${split}_${subset} --output data/predictions/split_${split}_${subset}.h5 --tf32
    done
done
```

This takes about a minute per file on a GPU. The released held-out predictions were generated with TensorFloat-32.
