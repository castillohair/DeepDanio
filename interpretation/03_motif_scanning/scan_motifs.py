"""
Scan the selected peaks of one cell state for matches to the cell state's motifs.

Peaks are scanned for matches to each trimmed motif using the actual
contributions in the cell state. A match requires a CWM similarity of at least
the 0.2 quantile of the motif's seqlets, a total absolute contribution of at
least the minimum of the motif's seqlets, and a mean PWM probability of at
least 0.25.

Inputs are the selected peaks, the training data sequences, the contributions,
the cell state's trimmed CWMs and PWMs and seqlets, and the motif clusters and
their names.

Matches are saved to '{matches_dir}/{cell_state_idx:02d}.tsv', with columns
'motif', 'cluster', 'cluster_name', 'peak_id', 'start', 'end' (0-based,
exclusive), 'revcomp', 'cwm_contrib', 'cwm_match', and 'pwm_prob'. Cluster and
cluster name are empty for motifs that were not clustered.

"""
import argparse
from pathlib import Path

import pandas

from deepdanio import data, definitions, motif, sequence

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cell-state', type=str, required=True, help='Cell state name or index.')
    parser.add_argument(
        '--motifs-dir',
        type=Path,
        default=definitions.MOTIFS_DIR,
        help='Directory with one motif directory per cell state.',
    )
    parser.add_argument(
        '--matches-dir',
        type=Path,
        default=definitions.MOTIF_MATCHES_DIR,
        help='Output directory.',
    )
    args = parser.parse_args()

    cell_state_idx = int(args.cell_state) if args.cell_state.isdigit() else definitions.CELL_STATES.index(args.cell_state)
    cell_state = definitions.CELL_STATES[cell_state_idx]
    print(f"Cell state {cell_state_idx}: {cell_state}")

    # Peaks selected in the cell state, by decreasing specificity
    selected_df = pandas.read_csv(definitions.SELECTED_PEAKS_PATH, sep='\t')
    peak_ids = selected_df.loc[selected_df['cell_state'] == cell_state].sort_values('rank')['peak_id'].tolist()
    peaks_df, _ = data.load_training_data('peaks')
    seqs_onehot = sequence.one_hot_encode(peaks_df.loc[peak_ids, 'sequence'].values)
    # Actual contributions with shape (n_peaks, seq_length)
    contribs = data.load_contributions(peak_ids, [cell_state])[:, 0]

    print(f"Scanning {len(peak_ids):,} peaks...")
    match_df = motif.find_matches(seqs_onehot, contribs, cell_state, seq_ids=peak_ids, motifs_dir=args.motifs_dir)
    match_df = match_df.drop(columns='cell_state').rename(columns={'seq_id': 'peak_id'})

    args.matches_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.matches_dir / definitions.MOTIF_MATCHES_NAME.format(cell_state_idx=cell_state_idx)
    match_df.to_csv(output_path, sep='\t', index=False)
    print(f"Found {len(match_df):,} matches. Results saved to {output_path}.")
