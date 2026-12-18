# Provenance

## Experimental Cohorts

All recordings come from adult heterozygous $Gnb1^{K78R/+}$ mice exhibiting spontaneous absence-like spike-wave discharges (SWDs) recorded under Columbia University IACUC-approved protocols:

1. **Reticular Thalamic (RT) Multimodal Cohort ($n = 5$ mice: `M229`, `M233`, `M234`, `M237`, `M238`):** 10 recording sessions (24.0 h total), cortical EEG, nuchal EMG, and parvalbumin-positive ($\mathrm{PV}^+$) RT thalamic $\mathrm{Ca}^{2+}$ fiber photometry; 852 balanced event windows (426 ictal, 426 non-ictal).
2. **Thalamocortical (TC, stored on disk as `VPM`) Multimodal Cohort ($n = 4$ mice: `M710`, `M711`, `M1079`, `M1080`):** 18 recording sessions (17.9 h total), cortical EEG, nuchal EMG, and $\mathrm{CaMKII}^+$ thalamocortical $\mathrm{Ca}^{2+}$ fiber photometry; 714 balanced event windows (357 ictal, 357 non-ictal).
3. **External Chronic EEG/EMG Cohort (stored on disk as `GNB1`, $n = 10$ mice: `M157–M160`, `M170–M173`, `M708–M709`):** 10 chronic recordings (35.0 h evaluated across continuous sessions capped at 4.0 h/mouse for 1-Hz operational evaluation), cortical EEG and nuchal EMG with binary wakefulness/NREM vigilance-state annotations; 1,932 balanced event windows (966 ictal: 684 wakefulness, 282 NREM; 966 vigilance-state-matched non-ictal).

## Artifact Scope & Hygiene

- **Included in Git:** Active modeling, preprocessing, training, baseline, control, and evaluation code (`common/`, `scripts/`), processed 9-mouse thalamic event CSVs (`data/processed/`), compact weight-free JSON benchmark summaries (`results/benchmark/`), compact thalamic probability snapshots (`results/paper/`), and publication figures (`docs/figures/`).
- **Excluded from Git:** Multi-gigabyte raw `.mat` recordings, trained model checkpoints (`*.pth`), intermediate training caches (`outputs/`), and local environment/cluster paths.
