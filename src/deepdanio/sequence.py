import itertools

import Bio.Seq
import Bio.SeqIO
import Bio.SeqRecord
import editdistance
import numpy
import scipy.spatial.distance

# One-hot encoding of each byte value. Bases other than ACGT are encoded as zeros.
_ONEHOT_LOOKUP = numpy.zeros((256, 4), dtype=numpy.float32)
for _idx, _base in enumerate('ACGT'):
    _ONEHOT_LOOKUP[ord(_base), _idx] = 1
    _ONEHOT_LOOKUP[ord(_base.lower()), _idx] = 1

_REVCOMP_TABLE = str.maketrans('ACGTNacgtn', 'TGCANtgcan')


def one_hot_encode(seqs):
    """
    One-hot encode DNA sequences of equal length.

    Parameters
    ----------
    seqs : array-like of str
        Sequences, all of the same length.

    Returns
    -------
    numpy.ndarray
        Array with shape (n_seqs, seq_length, 4), with channels ordered A, C,
        G, T.

    """
    seqs_bytes = numpy.asarray(seqs, dtype='S')
    seq_length = seqs_bytes.dtype.itemsize
    if not all(len(s) == seq_length for s in seqs_bytes):
        raise ValueError("All sequences must have the same length.")
    seqs_uint8 = seqs_bytes.view(numpy.uint8).reshape(len(seqs_bytes), seq_length)
    return _ONEHOT_LOOKUP[seqs_uint8]


def one_hot_decode(seqs_onehot):
    """
    Decode one-hot encoded DNA sequences.

    The highest scoring base is taken at each position, so position
    probability matrices decode to their consensus sequence.

    Parameters
    ----------
    seqs_onehot : numpy.ndarray
        Array with shape (n_seqs, seq_length, 4), with channels ordered A, C,
        G, T.

    Returns
    -------
    list of str
        Sequences.

    """
    bases = numpy.array(list('ACGT'))
    return [''.join(seq) for seq in bases[numpy.argmax(seqs_onehot, axis=-1)]]


def revcomp(seq):
    """
    Reverse complement a DNA sequence.

    Parameters
    ----------
    seq : str
        Sequence.

    Returns
    -------
    str
        Reverse complement.

    """
    return seq.translate(_REVCOMP_TABLE)[::-1]


def load_fasta(filepath):
    """
    Load sequences from a FASTA file.

    Parameters
    ----------
    filepath : str or pathlib.Path
        Path to the FASTA file.

    Returns
    -------
    dict
        Sequences indexed by record ID.

    """
    seqs = {}
    for record in Bio.SeqIO.parse(str(filepath), 'fasta'):
        if record.id in seqs:
            raise ValueError(f"Duplicate record ID '{record.id}' in {filepath}.")
        seqs[record.id] = str(record.seq)

    return seqs


def save_fasta(seqs, filepath):
    """
    Save sequences to a FASTA file.

    Parameters
    ----------
    seqs : dict
        Sequences indexed by record ID.
    filepath : str or pathlib.Path
        Path to the FASTA file.

    """
    records = [
        Bio.SeqRecord.SeqRecord(Bio.Seq.Seq(seq), id=seq_id, description='')
        for seq_id, seq in seqs.items()
    ]
    Bio.SeqIO.write(records, str(filepath), 'fasta')


def paired_edit_distances(seqs, random_seed=None):
    """
    Edit distances between random pairs of sequences.

    Each sequence is paired with another one, drawn by shuffling until no
    sequence is paired with itself, and its distance is divided by the length
    of the longer sequence of the pair. A sequence can be drawn as the partner
    of several others, so the pairs are not independent.

    Parameters
    ----------
    seqs : list of str
        Sequences, at least two.
    random_seed : int, optional
        Seed of the shuffling.

    Returns
    -------
    numpy.ndarray
        Distances with shape (n_seqs,).

    """
    if len(seqs) < 2:
        raise ValueError("At least two sequences are needed to form a pair.")

    rng = numpy.random.default_rng(random_seed)
    pair_idx = numpy.arange(len(seqs))
    while numpy.any(pair_idx == numpy.arange(len(seqs))):
        rng.shuffle(pair_idx)

    distances = []
    for seq, paired_seq in zip(seqs, [seqs[i] for i in pair_idx]):
        distances.append(editdistance.eval(seq, paired_seq) / max(len(seq), len(paired_seq)))

    return numpy.array(distances)


def min_nmer_distances(seqs, nmer=4):
    """
    Distance of each sequence to its closest other sequence in n-mer space.

    Sequences are represented by the frequencies of all n-mers they contain,
    and compared with the euclidean distance.

    Parameters
    ----------
    seqs : list of str
        Sequences, at least two, containing only A, C, G, and T.
    nmer : int, optional
        Length of the n-mers.

    Returns
    -------
    numpy.ndarray
        Distances with shape (n_seqs,).

    """
    if len(seqs) < 2:
        raise ValueError("At least two sequences are needed to compare.")

    nmer_idx = {''.join(k): i for i, k in enumerate(itertools.product('ACGT', repeat=nmer))}
    counts = numpy.zeros((len(seqs), len(nmer_idx)))
    for seq_idx, seq in enumerate(seqs):
        for pos in range(len(seq) - nmer + 1):
            counts[seq_idx, nmer_idx[seq[pos:pos + nmer]]] += 1
    freqs = counts / counts.sum(axis=1, keepdims=True)

    distances = scipy.spatial.distance.squareform(scipy.spatial.distance.pdist(freqs))
    numpy.fill_diagonal(distances, numpy.inf)

    return distances.min(axis=1)
