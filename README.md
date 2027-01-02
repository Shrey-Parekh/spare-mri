# SPARE-MRI

**S**elective contrast for **PA**thological **RE**sponse prediction with breast **MRI**

## Aim

1. Flag patients unlikely to reach pathological complete response (pCR) from early contrast-free MRI, with a limit on false alerts.
2. Measure how many patients could be assessed without contrast, using it only when the contrast-free result is uncertain.

The output is a research flag for clinician review. It is not a treatment decision.

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
```

## Folders

| Path | Contents |
|---|---|
| `config.yaml` | All settings |
| `src/spare_mri/` | Code |
| `tests/` | Tests |
| `data/raw/` | Downloaded spreadsheets, never edited |
| `data/processed/` | Data made by the code |
| `outputs/` | Results, figures and models |

Git ignores everything in `data/` and `outputs/`.

## Data

| Dataset | Use |
|---|---|
| [ACRIN 6698](https://www.cancerimagingarchive.net/collection/acrin-6698/) | Main training and testing |
| [I-SPY2](https://www.cancerimagingarchive.net/collection/ispy2/) | Pretraining only |
| [MAMA-MIA](https://www.synapse.org/Synapse:syn60868042) | Tumour segmentation pretraining only |

## Usable patients

Save these two files from the ACRIN 6698 page in `data/raw/`, then run `uv run python -m spare_mri.cohort`.

| File on the page | Save as |
|---|---|
| Full Collection Ancillary Patient Information | `acrin6698_patients.xlsx` |
| Full collection image digest (NBIA) | `acrin6698_series.xlsx` |

| Requirement, applied in order | Patients | pCR | Non-pCR |
|---|---|---|---|
| All patients | 385 | 84 | 177 |
| MRI at both visits | 258 | 84 | 173 |
| pCR result known | 257 | 84 | 173 |
| DWI passed quality check at both visits | 228 | 72 | 156 |
| DWI, ADC and tumour mask at both visits | 228 | 72 | 156 |
| T2-weighted at both visits | 227 | 72 | 155 |
| Contrast MRI at both visits | **225** | **72** | **153** |

The counts come from the scan list. All 2,412 downloaded series were then checked for missing or unreadable images, and none were found.

## Download the scans

About 70 GB for all 225 patients, from the free [NCI Imaging Data Commons](https://portal.imaging.datacommons.cancer.gov/). Set `paths.scans` in `config.yaml` to a drive with enough space. Finished series are skipped, so the command can be stopped and run again.

```
uv run python -m spare_mri.download --patient ACRIN-6698-982086
uv run python -m spare_mri.download --all
```

## Preprocessing

`uv run python -m spare_mri.preprocess` takes about 2 minutes. It writes one file per patient to `data/processed/crops/` and the tumour ADC and volume at each visit to `data/processed/tumours.csv`.

Each visit is an array of (slice, channel, 128, 128) covering 96 × 96 mm around the tumour, on every slice from its lowest to its highest point.

| Channel | Content | Scale |
|---|---|---|
| 0 | DWI at b=800 | 0 to 1 from the 1st to the 99th percentile of the whole scan, brighter values kept above 1 |
| 1 | ADC | 10⁻³ mm²/s, limited to 0 to 3 |
| 2 | T2-weighted | 0 to 1 from the 1st to the 99th percentile of the crop, brighter values kept above 1 |

- ADC is calculated from all b-values. The supplied ADC maps are almost blank outside the tumour in some patients, which would show the model where the tumour is.
- When a visit has two DWI sets, the one taken in the same position as the T2-weighted scan is used.
- Two T2-weighted scans were taken in another position and are shifted to match the DWI, to within about one slice (4 mm).
- Crops are placed with the ACRIN tumour masks, so results from them are a best case until step 3 replaces the masks.

### Repeat-scan check

`uv run python -m spare_mri.repeat` takes about 1 minute. It compares preprocessing settings on the 54 patients whose DWI was scanned twice at one visit, using five measurements of the tumour (mean, spread, 10th and 90th percentile, gradient) in both DWI and ADC. A setting replaces the first version only if the 99% interval of its gain in mean ICC is above zero. This rule was committed before the first full run, and pCR results are not used.

| Setting | Mean ICC | Gain (99% interval) |
|---|---|---|
| First version: scaled on the crop, 128 pixels, no motion correction | 0.722 | |
| DWI scaled on the whole volume | 0.827 | 0.105 (-0.053 to 0.237) |
| DWI scaled on the body | 0.780 | 0.058 (-0.096 to 0.205) |
| 96 pixels (1 mm) | 0.715 | -0.006 (-0.015 to 0.003) |
| 64 pixels (1.5 mm) | 0.716 | -0.006 (-0.027 to 0.022) |
| 48 pixels (2 mm) | 0.712 | -0.010 (-0.035 to 0.014) |
| Motion correction between b-values | 0.715 | -0.006 (-0.019 to 0.008) |
| DWI scaled on the crop, bright values kept | 0.780 | 0.058 (-0.033 to 0.134) |
| **DWI scaled on the whole volume, bright values kept** | **0.883** | **0.161 (0.040 to 0.290)** |
| DWI scaled on the body, bright values kept | 0.812 | 0.090 (-0.068 to 0.229) |

- The first version cut off values above the 99th percentile of the crop. On average this removed the detail in 41% of the tumour in DWI and 9% in T2-weighted scans. Both scales now keep bright values.
- The last three rows were added after this problem was found in the first run. The choice between them, by highest DWI ICC, was fixed before they were run.
- Scaling DWI on the whole volume is now used. Its DWI ICC is 0.91, against 0.59 for the first version. After removing differences between hospitals it is 0.86, against 0.47.
- Resolution is unchanged and there is no motion correction, because neither improved repeatability.
- Mean tumour ADC is highly repeatable (ICC 0.97, within-patient variation 5.4%).
- Each repeat has its own hand-drawn mask, so the differences include drawing as well as scanning. T2-weighted scans were not repeated and could not be tested.

## Patient splits and baseline

```
uv run python -m spare_mri.splits
uv run python -m spare_mri.baseline
```

The first command puts each patient in one of 5 folds, balanced by pCR and subtype, and writes `data/processed/splits.csv`. Every model uses these folds.

The second fits logistic regressions that predict non-pCR, and writes predictions and scores to `outputs/`. ADC change is the percentage change in mean tumour ADC from V0 to V1. Each patient is predicted by a model fitted on the other four folds.

| Model | AUC (95% interval) | Brier score |
|---|---|---|
| Subtype | 0.72 (0.65 to 0.79) | 0.183 |
| ADC change | 0.52 (0.44 to 0.60) | 0.219 |
| ADC change and subtype | 0.70 (0.62 to 0.77) | 0.184 |

- AUC is the mean over folds. Intervals come from resampling patients and do not include the variation from refitting the models.
- Mean ADC change at V1 did not improve on subtype alone (AUC difference -0.02, 95% interval -0.06 to 0.01). The main model must be compared with subtype alone.
- ADC change uses the ACRIN tumour masks.
- `cohort.csv` also marks the 190 patients in the published BMMR2 challenge split (117 training, 73 test). These folds include its test patients, so a comparison with BMMR2 results needs a model developed on its training patients only.

## Tumour finder

nnU-Net learns to outline the tumour from DWI, ADC and T2-weighted scans. The ACRIN masks are used as training labels only. Needs an NVIDIA graphics card with 8 GB of memory, and about 20 GB of disk space at `paths.nnunet`.

```
uv run python -m spare_mri.localise prepare
uv run python -m spare_mri.localise train
uv run python -m spare_mri.localise score
```

The first command takes about 5 minutes. It saves the whole scan of each visit, so the tumour position is not given away, and uses the same 5 patient folds as every other model. The second trains all folds. It can be stopped and run again, and continues from the last checkpoint. The third compares the outlines with the ACRIN masks at the original scan size. Add `--folds 0` to train or score one fold.

One epoch takes 131 seconds on an RTX 4060 Ti, so 100 epochs on 5 folds take about 19 hours. The graphics card sets the speed: it is fully used, and loading the data adds no delay. A 5-epoch test on fold 0 ran to the end. Its scores are not results.

The exported scans were checked for all 450 visits. Every mask lies where its DICOM file places it, all three channels cover the tumour and share one grid, no scan is repeated, and no patient is in both the training and test part of a fold.

Fixed before the full training:

- 3D full-resolution model, 100 epochs, final checkpoint. Each patient is outlined by the model that did not train on them.
- Measures: Dice per visit, share of tumours found (any overlap), and agreement of tumour ADC and volume with the ACRIN masks.

The plan was first 250 epochs. It was changed to 100 on 2027-01-02 to save time, after 8 epochs on fold 0 and before any full result. If the outlines are poor, a longer training will be tried and both will be reported.

### Fold 0 after 100 epochs

90 visits from 45 patients the model did not train on. The targets were set before this result.

| Measure | Result | Target |
|---|---|---|
| Mean Dice | 0.49 (95% interval 0.43 to 0.54), median 0.58 | 0.70 |
| Tumours found | 82 of 90 | 81 |
| ICC of tumour ADC with the mask | 0.54 | 0.90 |
| ICC of tumour volume with the mask | 0.83 | |

- Dice is 0.58 at V0 and 0.39 at V1. All 45 tumours are found at V0 and 37 at V1.
- Dice is 0.25 for the 21 tumours under 1 ml, and 0.53 to 0.59 for larger ones.
- 52 visits have at least one false spot. With every false spot removed, using the masks, the ADC ICC would be 0.89 on the 82 visits where the tumour was found.
- Keeping only the largest spot is worse: 73 tumours found and an ADC ICC of 0.45.
- The ICC of the ADC change from V0 to V1 is 0.29, so these outlines cannot replace the masks yet.

### 150 epochs

Fold 0 is trained again from the start for 150 epochs, with `--folds 0 --trainer nnUNetTrainer_150epochs`. Nothing else changes, and the same 90 visits are scored. Rule, set on 2027-01-02 before this run: 150 epochs replaces 100 only if mean Dice rises by at least 0.02 and the 95% interval of the gain, resampling patients, is above zero. Both results will be reported.

## Rules

- Split by patient. All visits from one patient stay in one split.
- Remove every ACRIN 6698 evaluation patient from the pretraining data.
- Fit normalisation on training patients only.
- Do not use the ACRIN tumour masks as test-time input for the contrast-free model. They were drawn with help from contrast images.
- Of the patients flagged as unlikely to reach pCR, at most 10% may reach it. This limit was set before any model results were seen.
- Fix the rule for "uncertain" before looking at test results.

## Steps

- [x] 1. Count usable ACRIN 6698 patients
- [x] 2. Preprocessing and patient splits
- [ ] 3. Tumour localisation without contrast
- [ ] 4. Baselines: subtype and ADC change (done), other clinical data, radiomics, published DWI model
- [ ] 5. Main model, with and without contrast
- [ ] 6. Two-step pathway and false-alert limit
- [ ] 7. Results by centre and subtype
