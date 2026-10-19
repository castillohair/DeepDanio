import functools

import numpy
import shap
from deeplift.dinuc_shuffle import dinuc_shuffle
from tensorflow import keras

# Reference settings used for all contributions in this repository
REF_SEED = 20231218
N_REFS = 10


# Contribution scores
#####################
# Adapted from
# https://github.com/AvantiShri/colab_notebooks/blob/ecf2909528ff47dbc36c87666b44520f07cbaab2/labmeeting/Oct18/DeepSHAP_Unimodal_Input.ipynb

def dinuc_shuffle_refs(input_modes, seed=REF_SEED, n_refs=N_REFS):
    """
    Generate dinucleotide-shuffled references for one sequence.

    The random generator is reset for every sequence, so each sequence always
    gets the same references.

    Parameters
    ----------
    input_modes : list of numpy.ndarray
        Single-element list with a one-hot sequence of shape (seq_length, 4).
    seed : int, optional
        Random seed.
    n_refs : int, optional
        Number of references.

    Returns
    -------
    list of numpy.ndarray
        Single-element list with references of shape (n_refs, seq_length, 4).

    """
    assert len(input_modes) == 1
    rng = numpy.random.RandomState(seed)
    return [numpy.array([dinuc_shuffle(input_modes[0], rng=rng) for _ in range(n_refs)])]


def combine_mult_and_diffref(mult, orig_inp, bg_data):
    """
    Compute hypothetical contributions from DeepSHAP multipliers.

    For each possible base at each position, the difference from reference is
    multiplied by the multipliers and summed across bases, giving the
    contribution that base would have if present. Results are averaged across
    references.

    Parameters
    ----------
    mult : list of numpy.ndarray
        Single-element list with multipliers of shape (n_refs, seq_length, 4).
    orig_inp : list of numpy.ndarray
        Single-element list with the one-hot sequence, shape (seq_length, 4).
    bg_data : list of numpy.ndarray
        Single-element list with references of shape (n_refs, seq_length, 4).

    Returns
    -------
    list of numpy.ndarray
        Single-element list with hypothetical contributions of shape
        (seq_length, 4).

    """
    assert len(orig_inp) == 1
    assert len(orig_inp[0].shape) == 2
    projected_hypothetical_contribs = numpy.zeros_like(bg_data[0]).astype('float')
    for base_idx in range(orig_inp[0].shape[-1]):
        hypothetical_input = numpy.zeros_like(orig_inp[0]).astype('float')
        hypothetical_input[:, base_idx] = 1.0
        hypothetical_diff_from_ref = hypothetical_input[None, :, :] - bg_data[0]
        projected_hypothetical_contribs[:, :, base_idx] = numpy.sum(hypothetical_diff_from_ref * mult[0], axis=-1)
    return [numpy.mean(projected_hypothetical_contribs, axis=0)]


def compute_contributions(
        model,
        seqs_onehot,
        output_idx,
        ref_seed=REF_SEED,
        n_refs=N_REFS,
        progress_message=None,
    ):
    """
    Compute hypothetical contribution scores of one model output with DeepSHAP.

    Requires the custom shap version listed in pyproject.toml. Actual
    contributions are obtained by multiplying the result by the one-hot
    sequences.

    Parameters
    ----------
    model : tensorflow.keras.Model
        Model to interpret. Ensembles should average outputs with a
        keras.layers.Average layer.
    seqs_onehot : numpy.ndarray
        One-hot sequences with shape (n_seqs, seq_length, 4).
    output_idx : int
        Index of the model output (cell state) to interpret.
    ref_seed : int, optional
        Random seed for dinucleotide-shuffled references.
    n_refs : int, optional
        Number of references per sequence.
    progress_message : int, optional
        If provided, print progress every this many sequences.

    Returns
    -------
    numpy.ndarray
        Hypothetical contributions with shape (n_seqs, seq_length, 4).

    """
    model_output = keras.Model(inputs=model.inputs, outputs=model.output[:, output_idx])

    # Handlers for ops not covered by shap. AddV2 is linear, and dilated
    # convolutions are implemented with SpaceToBatchND / BatchToSpaceND.
    op_handlers = shap.explainers._deep.deep_tf.op_handlers
    op_handlers['AddV2'] = shap.explainers._deep.deep_tf.passthrough
    op_handlers['BatchToSpaceND'] = shap.explainers._deep.deep_tf.linearity_1d(0)
    op_handlers['SpaceToBatchND'] = shap.explainers._deep.deep_tf.linearity_1d(0)

    explainer = shap.DeepExplainer(
        model=model_output,
        data=functools.partial(dinuc_shuffle_refs, seed=ref_seed, n_refs=n_refs),
        combine_mult_and_diffref=combine_mult_and_diffref,
    )
    return explainer.shap_values(seqs_onehot, check_additivity=False, progress_message=progress_message)
