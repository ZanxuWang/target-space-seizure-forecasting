# Data Use & Ethics Notice

## Included Processed Data

`data/processed/` contains processed, event-aligned CSV tensors for the nine thalamic $Gnb1^{K78R/+}$ mice (five RT, four TC/VPM; 1,566 balanced ictal and non-ictal windows; 5,376 samples per 21 s window at 256 Hz across EEG, EMG, and thalamic $\mathrm{Ca}^{2+}$ fiber photometry). Compact evaluation summaries for all 19 animals—including the ten-mouse external chronic EEG/EMG cohort (1,932 additional event windows; 3,498 total across 19 animals) and 76.8 h of continuous 1-Hz monitoring—are stored as weight-free JSON artifacts under `results/benchmark/`.

Raw multi-gigabyte continuous `.mat` recordings are not redistributed in Git due to size and institutional data-stewardship policies; they are available from the corresponding authors upon reasonable academic request.

## Ethics & Licensing

All animal experiments were performed in accordance with protocols approved by the Institutional Animal Care and Use Committee (IACUC) of Columbia University.

The [MIT License](LICENSE) applies solely to the software in this repository and does not assert ownership of, or grant rights beyond those already held for, the underlying experimental recordings. Users are responsible for complying with applicable institutional, ethical, and data-use policies.
