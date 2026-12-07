"""
Loss functions for designing sequences with Fast SeqProp.

Fast SeqProp optimizes a position probability matrix (PWM) per sequence and
takes two kinds of loss: one on the model predictions of the sampled
sequences, and one on the PWM itself.

"""
import numpy
import tensorflow
import tensorflow_probability


def target_loss(
        preds,
        target_idx,
        target_weight=1.0,
        non_target_weight=1.0,
        non_target_reduction='percentile',
        non_target_percentile=90,
    ):
    """
    Loss maximizing the prediction in a target cell state over all others.

    The target prediction is transformed with a square root, so that raising
    an already high prediction gives diminishing returns. Non-target
    predictions are collapsed into a single penalty, either as a percentile
    across cell states, which chases only the highest ones, or as their mean,
    which penalizes all of them equally.

    Parameters
    ----------
    preds : tensorflow.Tensor
        Predictions with shape (n_seqs, n_cell_states).
    target_idx : int
        Index of the cell state to maximize.
    target_weight : float, optional
        Weight of the target term.
    non_target_weight : float, optional
        Weight of the non-target term.
    non_target_reduction : {'percentile', 'mean'}, optional
        How non-target predictions are collapsed into one penalty.
    non_target_percentile : float, optional
        Percentile used when non_target_reduction is 'percentile'. Higher
        values give more specific sequences, at the cost of target activity.

    Returns
    -------
    tensorflow.Tensor
        Scalar loss.

    """
    non_target_idx = [i for i in range(preds.shape[-1]) if i != target_idx]
    preds_target = preds[:, target_idx]
    preds_non_target = tensorflow.gather(preds, non_target_idx, axis=1)

    target_score = -tensorflow.reduce_mean(tensorflow.where(
        preds_target < 0,
        preds_target,
        tensorflow.sqrt(preds_target),
    ))

    if non_target_reduction == 'percentile':
        non_target_score = tensorflow.reduce_mean(tensorflow_probability.stats.percentile(
            preds_non_target,
            non_target_percentile,
            interpolation='midpoint',
            axis=1,
        ))
    elif non_target_reduction == 'mean':
        non_target_score = tensorflow.reduce_mean(preds_non_target)
    else:
        raise ValueError(f"Unknown non_target_reduction '{non_target_reduction}'.")

    return target_weight*target_score + non_target_weight*non_target_score


def repeat_loss(pwm):
    """
    Loss penalizing the same base at adjacent positions.

    Parameters
    ----------
    pwm : tensorflow.Tensor
        Position probability matrices with shape (n_seqs, seq_length, 4).

    Returns
    -------
    tensorflow.Tensor
        Scalar loss.

    """
    return tensorflow.reduce_mean(pwm[:, :-1, :] * pwm[:, 1:, :])


def motif_match_scores(pwm, motif, score_threshold=None):
    """
    Match scores of a motif at every position, above a threshold.

    At each position the better match of the motif and its reverse complement
    is kept, and scores at or below the threshold are set to zero.

    Parameters
    ----------
    pwm : tensorflow.Tensor
        Position probability matrices with shape (n_seqs, seq_length, 4).
    motif : numpy.ndarray
        Position probability matrix of the motif, with shape (motif_length, 4).
    score_threshold : float, optional
        Minimum score to report. Default is a quarter of the sum of the motif,
        i.e. the score of a uniform sequence.

    Returns
    -------
    tensorflow.Tensor
        Scores with shape (n_seqs, seq_length - motif_length + 1).

    """
    motif = numpy.asarray(motif, dtype='float32')
    if score_threshold is None:
        score_threshold = 0.25 * motif.sum()

    # Channels of the convolution filter are the motif and its reverse complement
    conv_filter = numpy.stack([motif, motif[::-1, ::-1]], axis=-1)
    scores = tensorflow.nn.conv1d(
        pwm,
        tensorflow.constant(conv_filter),
        stride=1,
        padding='VALID',
    )

    return tensorflow.nn.relu(tensorflow.reduce_max(scores, axis=2) - score_threshold)


def pwm_loss(pwm, repeat_weight=1.0, penalized_motifs=None, match_weight=1.0):
    """
    Loss on the position probability matrices being optimized.

    Penalizes the same base at adjacent positions and, optionally, matches to
    each of a set of motifs, whose penalties add up.

    Parameters
    ----------
    pwm : tensorflow.Tensor
        Position probability matrices with shape (n_seqs, seq_length, 4).
    repeat_weight : float, optional
        Weight of the repeated base penalty.
    penalized_motifs : list of numpy.ndarray, optional
        Position probability matrices of the motifs to penalize, each with
        shape (motif_length, 4). Default is no motif penalty.
    match_weight : float, optional
        Weight of each motif match penalty.

    Returns
    -------
    tensorflow.Tensor
        Scalar loss.

    """
    loss = repeat_weight * repeat_loss(pwm)
    for motif in penalized_motifs or []:
        loss += match_weight * tensorflow.reduce_mean(motif_match_scores(pwm, motif))

    return loss


def sanitize_cell_state(cell_state):
    """
    Make a cell state name usable in a file name and a FASTA record ID.

    Parameters
    ----------
    cell_state : str
        Cell state name.

    Returns
    -------
    str
        Name with spaces replaced by underscores and slashes by '_or_'.

    """
    return cell_state.replace('/', '_or_').replace(' ', '_')
