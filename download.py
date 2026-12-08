"""
Download data, pretrained model weights, and precomputed results.

Each group of files is downloaded after confirmation, and skipped if already
present. Motif results are distributed as archives, which are extracted into
the data directory and then deleted.

"""
import tarfile

from deepdanio import definitions, download

# Motifs directory of the last cell state, used to check whether archives were extracted
LAST_MOTIFS_DIR = definitions.MOTIFS_DIR / definitions.MOTIFS_CELL_STATE_DIR_NAME.format(
    cell_state_idx=len(definitions.CELL_STATES) - 1
)

# Files: description, and list of (URL, local path)
FILE_GROUPS = [
    (
        "reference genome (530 MB, only needed to reprocess data or predict on genomic regions)",
        [(
            'https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/002/035/GCF_000002035.6_GRCz11/GCF_000002035.6_GRCz11_genomic.fna.gz',
            definitions.GENOME_FASTA_PATH,
        )],
    ),
    (
        "raw scATAC-seq data (370 MB, only needed to reprocess data)",
        [(f'{download.BASE_URL}/{definitions.PEAK_CPM_PATH.name}', definitions.PEAK_CPM_PATH)],
    ),
    # Chromosome splits are tracked in git and not downloaded
    (
        "processed training data (170 MB)",
        [(f'{download.BASE_URL}/{definitions.TRAINING_DATA_PATH.name}', definitions.TRAINING_DATA_PATH)],
    ),
    (
        "DeepDanio model weights (250 MB)",
        [(f'{download.BASE_URL}/{p.name}', p) for p in definitions.DEEPDANIO_MODEL_PATHS.values()],
    ),
    (
        "ensemble predictions of all peaks (180 MB, only needed for peak selection)",
        [(f'{download.BASE_URL}/{definitions.ENSEMBLE_PREDICTIONS_PATH.name}', definitions.ENSEMBLE_PREDICTIONS_PATH)],
    ),
    (
        "held-out predictions of each split model (130 MB, only needed to evaluate model performance)",
        [(f'{download.BASE_URL}/{p.name}', p) for p in definitions.HELD_OUT_PREDICTIONS_PATHS.values()],
    ),
    (
        "selected peaks table (80 MB)",
        [(f'{download.BASE_URL}/{definitions.SELECTED_PEAKS_PATH.name}', definitions.SELECTED_PEAKS_PATH)],
    ),
    (
        "contribution scores (26 GB)",
        [(f'{download.BASE_URL}/{definitions.CONTRIBUTIONS_PATH.name}', definitions.CONTRIBUTIONS_PATH)],
    ),
    (
        "synthetic enhancer tables and contributions (1.5 MB)",
        [(f'{download.BASE_URL}/{p.name}', p) for p in [
            definitions.SYNTHETIC_SEQUENCES_PATH,
            definitions.NATURAL_SEQUENCES_PATH,
            definitions.SYNTHETIC_INACTIVATED_PATH,
            definitions.NATURAL_INACTIVATED_PATH,
            definitions.SYNTHETIC_CONTRIBUTIONS_PATH,
        ]],
    ),
]

# Archives: description, name, and a file whose presence indicates that the archive was extracted
ARCHIVES = [
    (
        "motifs, seqlets, motif clusters, and cluster names (110 MB)",
        'motifs.tar.gz',
        definitions.MOTIF_CLUSTERS_PATH,
    ),
    (
        "TF-MoDISco results (1.1 GB, only needed to rerun motif extraction)",
        'modisco_results.tar.gz',
        LAST_MOTIFS_DIR / definitions.MODISCO_RESULTS_NAME,
    ),
    (
        "design runs (7.7 MB, only needed to inspect the designs)",
        'synthetic_designs.tar.gz',
        definitions.DESIGNS_DIR,
    ),
    (
        "motif matches (150 MB)",
        'motif_matches.tar.gz',
        definitions.MOTIF_MATCHES_DIR / definitions.MOTIF_MATCHES_NAME.format(
            cell_state_idx=len(definitions.CELL_STATES) - 1
        ),
    ),
]

if __name__ == '__main__':
    for description, url_path_list in FILE_GROUPS:
        if input(f"Download {description}? (Y/N): ").strip().lower() != 'y':
            continue
        download.download_files(url_path_list)

    for description, archive_name, extracted_path in ARCHIVES:
        if input(f"Download {description}? (Y/N): ").strip().lower() != 'y':
            continue
        if extracted_path.exists():
            print(f"{extracted_path} already exists, skipping.")
            continue
        archive_path = definitions.DATA_DIR / archive_name
        download.download_files([(f'{download.BASE_URL}/{archive_name}', archive_path)])
        print(f"Extracting {archive_path}...")
        with tarfile.open(archive_path) as f:
            f.extractall(definitions.DATA_DIR, filter='data')
        archive_path.unlink()
