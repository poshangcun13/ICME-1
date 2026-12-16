# Timing Shortcuts in EEG Decoding under Fixed Class and Offset Marginals

This repository contains the matched training experiments and the fixed-marginal coupling audit. The two entry points below run on a CPU without EEG recordings, pretrained weights, or network access after installation. Run all commands from the directory containing this file.

## 1. Reproduce the critical P300 A witness

Use a fresh Python 3.10 environment. For an exact match to the CPU reference environment use Python 3.10.20 and install `requirements-reference.txt`. For a current compatible Python environment use `requirements.txt`.

```sh
python -m pip install -r requirements-reference.txt
python reproduce.py
python -m pytest -q tests src/mce
```

The script uses the two published 3 × 3 matrices for the difference between all-offset ridge and association-trained ridge. It fixes the target fraction at 1/6 and the early, center and late masses at 0.4, 0.2 and 0.4. It finds the smallest total variation radius where the **source** difference reaches −0.02 AUROC. It then evaluates this same joint table on the official **test** matrix.

| Quantity | Expected value |
| --- | ---: |
| Exact critical radius | 0.401463 |
| Test gap at independence | +0.0457 |
| Test gap at the frozen witness | −0.0533 |

The JSON output includes the joint table, the three- and five-scenario controls, two grids, boundary rays, bisection and the exact radius paths. An unreachable threshold has a null radius. The exact result concerns the empirical score matrices and the specified within-class allocation. Recomputing confidence intervals requires block-level observations.

## 2. Audit aligned model scores

```sh
python src/mce/audit_frontier_scores.py --scores examples/frozen_scores.csv --output audit.json
```

The example is synthetic. Each row has a model ID, unit ID, trial ID, binary label and three finite scores for the same trial. Larger scores favor the positive class. Every model must cover the same trials with the same labels. Use both classes in each unit. The default offset masses are 0.4, 0.2 and 0.4. The default AUROC threshold is 0.50 and the drop threshold is 0.05.

- `src/mce/evaluation.py` constructs the pairwise AUROC cells and the feasible coupling domain.
- `src/mce/frontier.py` minimizes model scores and paired model differences in the same environment.
- `src/mce/frontier_radius_paths.py` solves the first threshold crossing as the feasible domain expands.
- `src/mce/audit_scores.py` supports a separate calibration CSV and test CSV for the single-model audit.

## 3. Refit the matched experiments

Use data you have permission to process. Raw recordings, participant-level outputs, third-party model code, weights and caches are excluded. Keep run directories private. For the reference CPU rerun, set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 before starting Python. The experiment scripts set their own split, allocation and resampling seeds.

| Setting | Default | Purpose |
| --- | --- | --- |
| `EEG_DATA_DIR` | `data/` | Parent of the dataset folders |
| `EEG_RUN_DIR` | `evidence_runs/` | Paired experiment inputs, outputs and official P300 label strings |
| `MCD_STAGE_DIR` | `data/MCD-EEG/Preprocessed EEG Data/` | Optional paired stage arrays |

### MCD-EEG

Place one copy each of `EEG_deaf.mat`, `EEG_hearing.mat`, `EEG_deaf_memory.mat` and `EEG_hearing_memory.mat` under `data/MCD-EEG/`. Each file contains an array of shape (participants, 60, 1600, 64), with 22 or 23 participants and consistent ordering across stages. Alternatively, use one NPY file per participant under each of `Reading_Stage/{deaf,hearing}/` and `Memory_Stage/{deaf,hearing}/` in the stage directory. Use identical filenames in both stages to preserve the pairing. The NPY layout takes precedence.

```sh
python src/contiguous_clock.py prepare mcd
python src/association_followup.py mcd contiguous logistic
python src/report_association_followup.py factorial
```

The five participant folds produce six AUROCs and the difference in reversal drops in `association_followup/factorial_2x3_auroc.csv` under the run directory. The reference interaction is 0.218 with a 95% interval of [0.176, 0.259]. For the circular-shift comparison run `python src/timing_features.py mcd` and use `circular` in the second command. For the temporal model replace `logistic` with `cnn` after installing the optional dependencies.

### PhysioNetMI and P300

Install the relevant optional dependencies in a separate environment with `python -m pip install -r requirements-experiments.txt`. The neural experiments also depend on the device and installed backend.

- Place the PhysioNet EEG Motor Movement/Imagery EDF tree under `data/PhysionetMI/eegmmidb/`, for example `S001/S001R04.edf`. Repeat the three continuous-window commands with `physio` in place of `mcd`.
- Place the BCI Competition III Wadsworth archive at `data/BCI III A/subject_A/BCI_Comp_III_Wads_2004.zip`. Preserve the original archive paths for subjects A and B. Place the two official 100-character answer strings in `official_p300_labels_A.txt` and `official_p300_labels_B.txt` in the run directory. The label reader checks the coding order against the training file.

```sh
python src/prepare_eeg.py p300_train
python src/contiguous_clock.py prepare p300_train
python src/contiguous_clock.py prepare p300_test
python src/association_followup.py p300 contiguous logistic
python src/p300_crop_control.py
python src/association_followup.py p300 contiguous_450ms logistic
python src/report_association_followup.py factorial
```

## 4. Rebuild the four-task coupling comparison

The score-bank workflow requires local upstream models. The file `models.json` records source revisions and SHA-256 hashes. Obtain each model under its own terms. Place the five source trees in `src/conference_2026/upstream/<model>/` and the four separate weights in `src/conference_2026/checkpoints/<model>/`. The two TFM weight files reside inside its source tree. Only load trusted code and weights. The checker reads local files, verifies the weights, and checks Git HEAD when present. For source archives verify the revision separately.

```sh
python check_backbones.py --write-manifests
python src/five_experiments/dose_surface.py mcd --full-only
python src/five_experiments/dose_surface.py physio --full-only
python src/five_experiments/dose_surface.py p300 --full-only
python src/conference_2026/audit.py brainpro mcd physio p300
```

Repeat the last command for `steegformer`, `leaf`, `tfm` and `codebrain` to produce all feature caches. Then run the following sequence.

```sh
python src/conference_2026/summarize_audit.py
python src/mce/run_frontier.py mcd physio p300 --fusion
python src/mce/evaluate_frontier.py mcd physio A B --root src/mce/frontier_results/fusion
python src/mce/compare_coupling_baselines.py
python src/mce/confirm_critical_witnesses.py
```

The final two commands consume the same 12 frozen score files, covering five MCD-EEG folds, five PhysioNetMI folds and two P300 subjects. To use existing score files, pass the same `--scores` directory to both commands. The comparison writes case-level results, critical radii, timing and witnesses to `src/mce/frontier_results/strong_coupling_baselines/`. The confirmation step keeps the selected coupling fixed on the test split. Run times depend on hardware.

## 5. Additional experiments

| Analysis | Entry point or requirements |
| --- | --- |
| Offset amplitude × association strength | Run `src/five_experiments/dose_surface.py` with a dataset name and omit `--full-only`. |
| Cross-subject width and timing comparisons | `src/mce/confirm_coupling_baselines.py` supports `--radius 0.2`, `--radius 1` and a separate `--replay` mode. Use distinct output directories. |
| Measured hardware delay replay | Supply `src/independent_timing_validation/input/timing_megastudy_raw.zip` and run `python src/independent_timing_validation/hardware_replay.py all`. |
| ECG transfer | `src/five_experiments/ecg_transfer.py` uses MIT-BIH records and accesses PhysioNet. |
| Architecture controls | `src/five_experiments/model_audit.py` and `src/five_experiments/eegpt_audit.py`. The EEGPT script additionally expects `eegpt-mirror-config.json` and `eegpt-mirror.safetensors` in the adjacent `cache/` directory and a separate EEGPT-compatible Braindecode environment. |
| Mechanism and risk prediction | `src/e1_mechanism/` contains the linear and architecture analyses. `src/e2_risk/build_cells.py` constructs the prediction inputs for `src/e2_risk/validate.py`. |

Supplementary scripts depend on the corresponding data and feature caches. Use a separate working copy for experiments that create local arrays or predictions. Only the synthetic CSV and the two published aggregate matrices are bundled as example inputs.
