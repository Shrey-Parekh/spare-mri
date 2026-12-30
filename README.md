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

`uv run python -m spare_mri.preprocess` takes about 5 minutes. It writes one file per patient to `data/processed/crops/` and the tumour ADC and volume at each visit to `data/processed/tumours.csv`.

Each visit is an array of (slice, channel, 128, 128) covering 96 × 96 mm around the tumour, on every slice from its lowest to its highest point.

| Channel | Content | Scale |
|---|---|---|
| 0 | DWI at b=800 | 0 to 1, from the 1st to the 99th percentile of the crop |
| 1 | ADC | 10⁻³ mm²/s, limited to 0 to 3 |
| 2 | T2-weighted | 0 to 1, as for DWI |

- ADC is calculated from all b-values. The supplied ADC maps are almost blank outside the tumour in some patients, which would show the model where the tumour is.
- When a visit has two DWI sets, the one taken in the same position as the T2-weighted scan is used.
- Two T2-weighted scans were taken in another position and are shifted to match the DWI, to within about one slice (4 mm).
- Crops are placed with the ACRIN tumour masks, so results from them are a best case until step 3 replaces the masks.

## Rules

- Split by patient. All visits from one patient stay in one split.
- Remove every ACRIN 6698 evaluation patient from the pretraining data.
- Fit normalisation on training patients only.
- Do not use the ACRIN tumour masks as test-time input for the contrast-free model. They were drawn with help from contrast images.
- Fix the false-alert limit and the rule for "uncertain" before looking at test results.

## Steps

- [x] 1. Count usable ACRIN 6698 patients
- [ ] 2. Preprocessing (done) and patient splits
- [ ] 3. Tumour localisation without contrast
- [ ] 4. Baselines: clinical, ADC change, radiomics, published DWI model
- [ ] 5. Main model, with and without contrast
- [ ] 6. Two-step pathway and false-alert limit
- [ ] 7. Results by centre and subtype
