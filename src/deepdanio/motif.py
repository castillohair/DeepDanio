from pathlib import Path

import numpy
import pandas
from memelite.io import read_meme
from numba import njit

from deepdanio import definitions, sequence

MEME_HEADER = """MEME version 5

ALPHABET= ACGT

Background letter frequencies
A 0.25 C 0.25 G 0.25 T 0.25

"""


def load_meme(filepath):
    """
    Load motifs from a MEME file.

    Parameters
    ----------
    filepath : str or pathlib.Path
        Path to the MEME file.

    Returns
    -------
    dict
        Matrices with shape (motif_length, 4), indexed by motif ID. Motif
        names following the ID in the MEME file are ignored.

    """
    return {key.split()[0]: matrix.T for key, matrix in read_meme(str(filepath)).items()}


def save_meme(motifs, filepath, nsites=None):
    """
    Save motifs to a MEME file with uniform background frequencies.

    Motif IDs are also written as alternative names, which some tools require.

    Parameters
    ----------
    motifs : dict
        Matrices with shape (motif_length, 4), indexed by motif ID.
    filepath : str or pathlib.Path
        Path to the MEME file.
    nsites : dict, optional
        Number of sites of each motif, indexed by motif ID. Default is 1.

    """
    meme_str = MEME_HEADER
    for motif_id, matrix in motifs.items():
        motif_nsites = 1 if nsites is None else nsites[motif_id]
        meme_str += f"MOTIF {motif_id} {motif_id}\n"
        meme_str += f"letter-probability matrix: alength= 4 w= {len(matrix)} nsites= {motif_nsites}\n"
        for row in matrix:
            meme_str += ' '.join(f'{v:.6f}' for v in row) + '\n'
        meme_str += '\n'

    with open(filepath, 'w') as f:
        f.write(meme_str)


# Motif scanning based on contribution weight matrices (CWMs)
#############################################################

@njit
def jaccard_similarity(x, y):
    """
    Continuous Jaccard similarity between two arrays.

    Based on "Technical Note on Transcription Factor Motif Discovery from
    Importance Scores (TF-MoDISco) version 0.5.6.5".

    Parameters
    ----------
    x, y : numpy.ndarray
        Arrays of the same shape.

    Returns
    -------
    float
        Jaccard similarity.

    """
    abs_x = numpy.abs(x)
    abs_y = numpy.abs(y)
    intersection = numpy.sum(numpy.minimum(abs_x, abs_y) * numpy.sign(x) * numpy.sign(y))
    union = numpy.sum(numpy.maximum(abs_x, abs_y))
    return intersection / union


def cwm_similarity(seq_onehot, seq_contrib, cwm, revcomp=True):
    """
    Compare a CWM to the contributions of a sequence at every position.

    Based on "Base-resolution models of transcription-factor binding reveal
    soft motif syntax" (Avsec et al., 2021).

    Parameters
    ----------
    seq_onehot : numpy.ndarray
        One-hot sequence with shape (seq_length, 4).
    seq_contrib : numpy.ndarray
        Hypothetical contributions with shape (seq_length, 4), or actual
        contributions with shape (seq_length, 1).
    cwm : numpy.ndarray
        Contribution weight matrix with shape (motif_length, 4).
    revcomp : bool, optional
        Whether to also compare the reverse complement of the CWM.

    Returns
    -------
    score_contrib : numpy.ndarray
        Sum of absolute actual contributions in each window, with shape
        (seq_length - motif_length + 1,).
    score_match : numpy.ndarray
        Jaccard similarity between the normalized CWM and the normalized
        actual contributions in each window.
    revcomp_sel : numpy.ndarray
        Whether the reverse complement matched better in each window.

    """
    seq_length = seq_onehot.shape[0]
    motif_length = cwm.shape[0]
    n_windows = seq_length - motif_length + 1

    # Actual contributions
    contrib = seq_contrib * seq_onehot

    score_contrib = numpy.convolve(
        numpy.sum(numpy.abs(contrib), axis=1),
        numpy.ones(motif_length, dtype=int),
        'valid',
    )

    score_match = numpy.zeros(n_windows)
    revcomp_sel = numpy.zeros(n_windows, dtype=bool)
    cwm_norm = cwm / numpy.sum(numpy.abs(cwm))
    cwm_norm_rc = cwm_norm[::-1, ::-1]
    for pos in range(n_windows):
        window = contrib[pos:pos + motif_length, :]
        window_norm = window / numpy.sum(numpy.abs(window))
        score_match_fw = jaccard_similarity(window_norm, cwm_norm)
        if revcomp:
            score_match_rc = jaccard_similarity(window_norm, cwm_norm_rc)
            revcomp_sel[pos] = score_match_rc > score_match_fw
            score_match[pos] = max(score_match_fw, score_match_rc)
        else:
            score_match[pos] = score_match_fw

    return score_contrib, score_match, revcomp_sel


@njit
def scan_pwm(seq_onehot, pwm):
    """
    Sum of PWM probabilities of the sequence bases at every position.

    Parameters
    ----------
    seq_onehot : numpy.ndarray
        One-hot sequence with shape (seq_length, 4).
    pwm : numpy.ndarray
        Position probability matrix with shape (motif_length, 4).

    Returns
    -------
    numpy.ndarray
        Scores with shape (seq_length - motif_length + 1,).

    """
    motif_length = pwm.shape[0]
    n_windows = seq_onehot.shape[0] - motif_length + 1
    score = numpy.zeros(n_windows)
    for pos in range(n_windows):
        score[pos] = numpy.sum(seq_onehot[pos:pos + motif_length, :] * pwm)
    return score


def scan_cwm(
        seq_ids,
        seqs_onehot,
        seqs_contrib,
        cwm,
        pwm,
        match_threshold,
        contrib_threshold,
        pwm_threshold=0.25,
    ):
    """
    Find matches to a motif using its CWM, contributions, and PWM.

    A window is a match if its CWM Jaccard similarity is at least
    `match_threshold`, its total absolute contribution is at least
    `contrib_threshold`, and the mean PWM probability of its bases is at least
    `pwm_threshold`. The default PWM threshold of 0.25 is equivalent to a
    positive log-odds score against a uniform background. The strand of the
    PWM score follows the strand with the best CWM match.

    Parameters
    ----------
    seq_ids : list of str
        Sequence IDs.
    seqs_onehot : numpy.ndarray
        One-hot sequences with shape (n_seqs, seq_length, 4).
    seqs_contrib : array-like
        Hypothetical contributions with shape (n_seqs, seq_length, 4), or
        actual contributions with shape (n_seqs, seq_length, 1).
    cwm : numpy.ndarray
        Contribution weight matrix with shape (motif_length, 4).
    pwm : numpy.ndarray
        Position probability matrix with shape (motif_length, 4).
    match_threshold : float
        Minimum CWM Jaccard similarity.
    contrib_threshold : float
        Minimum total absolute contribution.
    pwm_threshold : float, optional
        Minimum mean PWM probability.

    Returns
    -------
    pandas.DataFrame
        One row per match, with columns 'seq_id', 'start', 'end', 'revcomp',
        'cwm_contrib', 'cwm_match', and 'pwm_prob'. Positions are 0-based,
        with exclusive ends.

    """
    pwm_rc = pwm[::-1, ::-1]
    motif_length = cwm.shape[0]

    matches = []
    for seq_id, seq_onehot, seq_contrib in zip(seq_ids, seqs_onehot, seqs_contrib):
        score_contrib, score_match, revcomp_sel = cwm_similarity(seq_onehot, seq_contrib, cwm, revcomp=True)
        pwm_score = numpy.where(
            revcomp_sel,
            scan_pwm(seq_onehot, pwm_rc),
            scan_pwm(seq_onehot, pwm),
        ) / motif_length

        is_match = (
            (score_match >= match_threshold)
            & (score_contrib >= contrib_threshold)
            & (pwm_score >= pwm_threshold)
        )
        for start in numpy.flatnonzero(is_match):
            matches.append((
                seq_id,
                start,
                start + motif_length,
                revcomp_sel[start],
                score_contrib[start],
                score_match[start],
                pwm_score[start],
            ))

    match_df = pandas.DataFrame(
        matches,
        columns=['seq_id', 'start', 'end', 'revcomp', 'cwm_contrib', 'cwm_match', 'pwm_prob'],
    )
    # Explicit types, which are otherwise lost without matches
    return match_df.astype({
        'start': int,
        'end': int,
        'revcomp': bool,
        'cwm_contrib': float,
        'cwm_match': float,
        'pwm_prob': float,
    })


# Matches to the motifs discovered in each cell state
#####################################################

# Quantile of seqlet CWM match scores used as match threshold
MATCH_QUANTILE = 0.2


def find_matches(
        seqs, contribs, cell_state, seq_ids=None, motifs=None,
        match_threshold_multiplier=1.0, motifs_dir=definitions.MOTIFS_DIR):
    """
    Find matches to the motifs of a cell state in sequences.

    Sequences are scanned with their contributions in the cell state. A match
    requires a CWM similarity of at least the MATCH_QUANTILE quantile of the
    motif's seqlets, a total absolute contribution of at least the minimum of
    the motif's seqlets, and a mean PWM probability of at least 0.25. Matches
    are annotated with the cluster of their motif and the cluster's name, which
    are missing for motifs that were not clustered.

    Parameters
    ----------
    seqs : str, list of str, pandas.Series, or numpy.ndarray
        Sequences, or one-hot sequences with shape (n_seqs, seq_length, 4).
    contribs : numpy.ndarray
        Actual contributions with shape (n_seqs, seq_length), or hypothetical
        contributions with shape (n_seqs, seq_length, 4), in the cell state.
    cell_state : str
        Cell state whose motifs are scanned.
    seq_ids : list, optional
        Sequence IDs. Default is the index of `seqs` if it is a Series, and
        sequence positions otherwise.
    motifs : list of str, optional
        IDs of the motifs to scan. Default is all motifs of the cell state.
    match_threshold_multiplier : float, optional
        The CWM similarity threshold is multiplied by this value. Below one it
        admits weaker matches, which some cell states need to find the motifs
        that their sequences are known to carry.
    motifs_dir : str or pathlib.Path, optional
        Directory with one motif directory per cell state.

    Returns
    -------
    pandas.DataFrame
        One row per match, with columns 'cell_state', 'motif', 'cluster',
        'cluster_name', 'seq_id', 'start', 'end', 'revcomp', 'cwm_contrib',
        'cwm_match', and 'pwm_prob'. Positions are 0-based, with exclusive
        ends.

    """
    if isinstance(seqs, str):
        seqs = [seqs]
    if seq_ids is None:
        seq_ids = seqs.index.tolist() if isinstance(seqs, pandas.Series) else list(range(len(seqs)))
    seqs_onehot = seqs if isinstance(seqs, numpy.ndarray) else sequence.one_hot_encode(list(seqs))
    contribs = numpy.asarray(contribs)
    if contribs.ndim == 2:
        contribs = contribs[..., None]

    # Motifs and seqlets of the cell state
    cell_state_idx = definitions.CELL_STATES.index(cell_state)
    cell_state_dir = Path(motifs_dir) / definitions.MOTIFS_CELL_STATE_DIR_NAME.format(cell_state_idx=cell_state_idx)
    cwms = load_meme(cell_state_dir / definitions.CWM_NAME)
    pwms = load_meme(cell_state_dir / definitions.PWM_NAME)
    seqlets_df = pandas.read_csv(cell_state_dir / definitions.SEQLETS_NAME, sep='\t')
    if motifs is None:
        motifs = list(cwms)

    match_dfs = []
    for motif_id in motifs:
        motif_seqlets_df = seqlets_df[seqlets_df['motif'] == motif_id]
        match_df = scan_cwm(
            seq_ids,
            seqs_onehot,
            contribs,
            cwms[motif_id],
            pwms[motif_id],
            match_threshold=(
                motif_seqlets_df['cwm_match'].quantile(MATCH_QUANTILE)
                * match_threshold_multiplier
            ),
            contrib_threshold=motif_seqlets_df['cwm_contrib'].min(),
        )
        match_df.insert(0, 'motif', motif_id)
        match_dfs.append(match_df)
    match_df = pandas.concat(match_dfs, ignore_index=True)

    # Cluster of each motif and cluster names
    clusters_df = pandas.read_csv(definitions.MOTIF_CLUSTERS_PATH, sep='\t')
    motif_clusters = clusters_df[clusters_df['cell_state'] == cell_state].set_index('motif')['cluster']
    cluster_names = pandas.read_csv(definitions.MOTIF_CLUSTER_NAMES_PATH, sep='\t', index_col='cluster')['name']
    match_df.insert(0, 'cell_state', cell_state)
    match_df.insert(2, 'cluster', match_df['motif'].map(motif_clusters))
    match_df.insert(3, 'cluster_name', match_df['cluster'].map(cluster_names))

    return match_df


def load_matches(cell_states=None, dirpath=definitions.MOTIF_MATCHES_DIR):
    """
    Load matches to the motifs of each cell state in its selected peaks.

    Parameters
    ----------
    cell_states : list of str, optional
        Cell states whose matches are loaded. Default is all cell states.
    dirpath : str or pathlib.Path, optional
        Directory with one match table per cell state.

    Returns
    -------
    pandas.DataFrame
        One row per match, with columns 'cell_state', 'motif', 'cluster',
        'cluster_name', 'peak_id', 'start', 'end', 'revcomp', 'cwm_contrib',
        'cwm_match', and 'pwm_prob'. Positions are 0-based, with exclusive
        ends. Cluster and cluster name are missing for motifs that were not
        clustered.

    """
    if cell_states is None:
        cell_states = definitions.CELL_STATES

    match_dfs = []
    for cell_state in cell_states:
        cell_state_idx = definitions.CELL_STATES.index(cell_state)
        filepath = Path(dirpath) / definitions.MOTIF_MATCHES_NAME.format(cell_state_idx=cell_state_idx)
        match_df = pandas.read_csv(filepath, sep='\t', dtype={'cluster': str, 'cluster_name': str})
        match_df.insert(0, 'cell_state', cell_state)
        match_dfs.append(match_df)

    return pandas.concat(match_dfs, ignore_index=True)


@njit
def _keep_non_overlapping(group_ids, starts, ends, max_overlap_frac):
    """
    Select matches within groups, from matches sorted by group and decreasing score.

    Each match is compared with every better match of its group, whether that
    match was kept or not, so that a match is reported only where it is the
    best of its neighborhood.

    Returns a boolean array indicating whether each match is kept.
    """
    keep = numpy.zeros(len(starts), dtype=numpy.bool_)
    group_start = 0
    for idx in range(len(starts)):
        if group_ids[idx] != group_ids[group_start]:
            group_start = idx
        keep[idx] = True
        for better_idx in range(group_start, idx):
            overlap = min(ends[idx], ends[better_idx]) - max(starts[idx], starts[better_idx])
            shorter_length = min(ends[idx] - starts[idx], ends[better_idx] - starts[better_idx])
            if overlap > 0 and overlap / shorter_length >= max_overlap_frac:
                keep[idx] = False
                break
    return keep


def remove_overlapping_matches(
        match_df, by, max_overlap_frac=0.5, score_col='cwm_match', score_offset=None):
    """
    Remove matches that overlap a better match.

    Matches are compared within groups of equal values in `by`. In each group,
    a match is kept unless it overlaps a better match by at least
    `max_overlap_frac` of the shorter of the two, whether that better match is
    itself kept or not.

    Parameters
    ----------
    match_df : pandas.DataFrame
        Matches, with columns 'start', 'end' (0-based, exclusive), `score_col`,
        and those in `by`.
    by : list of str
        Columns whose values define groups of competing matches, e.g.
        ['peak_id', 'cell_state', 'motif'] for overlaps of the same motif, or
        ['peak_id', 'cluster'] to also merge matches across cell states. An
        empty list compares all matches. Missing values form their own group.
    max_overlap_frac : float, optional
        Overlap with a better match that removes a match, as a fraction of the
        shorter of the two. 0 removes any overlap.
    score_col : str, optional
        Column used to rank matches, higher is better.
    score_offset : array-like, optional
        Value added to the score of each match for ranking only, aligned with
        the rows of `match_df`. Negative values make a match lose overlaps it
        would otherwise win, for example to prefer a full motif over the half
        of it that matches the same bases. Scores in the result are unchanged.

    Returns
    -------
    pandas.DataFrame
        Kept matches, in their original order and with their original index.

    """
    if len(by) > 0:
        group_ids = match_df.groupby(list(by), sort=False, dropna=False).ngroup().to_numpy()
    else:
        group_ids = numpy.zeros(len(match_df), dtype=int)

    # Matches sorted by group and decreasing score
    scores = match_df[score_col].to_numpy(dtype=float)
    if score_offset is not None:
        scores = scores + numpy.asarray(score_offset, dtype=float)
    order = numpy.lexsort((-scores, group_ids))
    keep = numpy.zeros(len(match_df), dtype=bool)
    keep[order] = _keep_non_overlapping(
        group_ids[order],
        match_df['start'].to_numpy()[order],
        match_df['end'].to_numpy()[order],
        max_overlap_frac,
    )

    return match_df[keep]
