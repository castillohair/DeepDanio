# Training

`train.py` trains a DeepDanio model on one chromosome split, using the processed training data. Training proceeds in rounds. Each round trains until validation loss stops improving, keeping the best weights, and starts with a new optimizer.

## Outputs

`data/models/deepdanio/deepdanio_split_{i}.h5`: trained model on split `i`. Weights of the models trained on splits 0, 1, and 2 can be downloaded with `download.py` in the repository root.

## Running

```
usage: train.py [-h] [--data-split-idx DATA_SPLIT_IDX] [--n-rounds N_ROUNDS]
                [--output-name OUTPUT_NAME] [--seed SEED] [--save-intermediate]
                [--save-checkpoints]
```

Models were trained with two rounds (the default) on chromosome splits 0, 1, and 2. For split 0:

```shell
python pipeline/02_training/train.py --data-split-idx 0
```

This produces `data/models/deepdanio/deepdanio_split_0.h5`. Existing models are not overwritten.

Training requires an NVIDIA GPU, and takes about 9 to 15 hours per split on an NVIDIA A10G GPU, at about 50 minutes per epoch. Weights depend on random initialization and negative sampling, which `--seed` fixes, and on nondeterministic GPU operations, so retrained models are not expected to match the released ones exactly.
