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
| `data/raw/` | Downloaded data, never edited |
| `data/processed/` | Data made by the code |
| `outputs/` | Results, figures and models |

Git ignores everything in `data/` and `outputs/`.

## Data

| Dataset | Use |
|---|---|
| [ACRIN 6698](https://www.cancerimagingarchive.net/collection/acrin-6698/) | Main training and testing |
| [I-SPY2](https://www.cancerimagingarchive.net/collection/ispy2/) | Pretraining only |
| [MAMA-MIA](https://www.synapse.org/Synapse:syn60868042) | Tumour segmentation pretraining only |

## Rules

- Split by patient. All visits from one patient stay in one split.
- Remove every ACRIN 6698 evaluation patient from the pretraining data.
- Fit normalisation on training patients only.
- Do not use the ACRIN tumour masks as test-time input for the contrast-free model. They were drawn with help from contrast images.
- Fix the false-alert limit and the rule for "uncertain" before looking at test results.

## Steps

- [ ] 1. Count usable ACRIN 6698 patients
- [ ] 2. Preprocessing and patient splits
- [ ] 3. Tumour localisation without contrast
- [ ] 4. Baselines: clinical, ADC change, radiomics, published DWI model
- [ ] 5. Main model, with and without contrast
- [ ] 6. Two-step pathway and false-alert limit
- [ ] 7. Results by centre and subtype
