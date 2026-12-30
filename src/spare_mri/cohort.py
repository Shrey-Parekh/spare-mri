"""Count the ACRIN 6698 patients that can be used, and list the scans to download."""

import pandas as pd

from spare_mri.config import load_config

VISITS = ("V0", "V1")
SCANS = {
    "ADC": r"ADC: from",
    "DWI": r"DWI TRACE: from",
    "MASK": r"DWI MASK: from",
    "DCE": r"VOLSER: .*original DCE",
    # Axial T2-weighted scans, without the fat, in-phase, out-of-phase and field maps.
    "T2W": r"^ISPY2: (?!Fat:|IP:|OP:|InPhase|OutPhase|Fieldmap|COR |Sag |.*_sag_).*(?:T2|STIR|TIRM|VISTA)",
}
# Repeat T2-weighted scans taken in the same position as the DWI, unlike the other T2 scan of that visit.
MATCHING_T2 = (
    "1.3.6.1.4.1.14519.5.2.1.7695.4164.188799754239389911906848927137",
    "1.3.6.1.4.1.14519.5.2.1.7695.4164.296145572879646012941129377489",
    "1.3.6.1.4.1.14519.5.2.1.7695.4164.133824955649997488802432076757",
)


def load_patients(path):
    df = pd.read_excel(path).rename(
        columns={
            "TCIA PATIENT ID": "patient",
            "T0": "V0",
            "T1": "V1",
            "QC_PASS_FAIL_T0": "qc_V0",
            "QC_PASS_FAIL_T1": "qc_V1",
            "hrher4g": "subtype",
        }
    )
    # The split used by the published BMMR2 challenge, empty for patients outside it.
    df["bmmr2"] = df["BMMR2_TRAIN"].map({1: "train"}).fillna(df["BMMR2_TEST"].map({1: "test"}))
    return df.set_index("patient")[["V0", "V1", "qc_V0", "qc_V1", "pcr", "subtype", "age", "bmmr2"]]


def load_series(path):
    df = pd.read_excel(path)
    out = pd.DataFrame(
        {
            "patient": df["Patient ID"],
            "site": df["Patient Name"].str.extract(r"\^Site-(\w+)\^")[0],
            "visit": "V" + df["Study Description"].str[-1],
            "description": df["Series Description"],
            "uid": df["Series Instance UID"],
            "images": df["Image Count"],
            "bytes": df["File Size"],
        }
    )
    out = out[out["visit"].isin(VISITS)].copy()
    for scan, pattern in SCANS.items():
        out.loc[out["description"].str.contains(pattern, case=False), "scan"] = scan
    return out


def select_cohort(patients, series):
    """Return the usable patients and the number left after each requirement."""
    found = series.dropna(subset="scan").groupby(["patient", "scan"])["visit"].nunique().unstack()
    both = found.reindex(index=patients.index, columns=list(SCANS)).eq(len(VISITS))
    steps = {
        "All patients": pd.Series(True, patients.index),
        "MRI at both visits": patients["V0"].eq(1) & patients["V1"].eq(1),
        "pCR result known": patients["pcr"].notna(),
        "DWI passed quality check at both visits": patients["qc_V0"].eq("PASS") & patients["qc_V1"].eq("PASS"),
        "DWI, ADC and tumour mask at both visits": both[["DWI", "ADC", "MASK"]].all(axis=1),
        "T2-weighted at both visits": both["T2W"],
        "Contrast MRI at both visits": both["DCE"],
    }
    keep = pd.Series(True, patients.index)
    flow = []
    for name, passed in steps.items():
        keep &= passed
        pcr = patients.loc[keep, "pcr"]
        flow.append((name, keep.sum(), pcr.eq("pCR").sum(), pcr.eq("Non-pCR").sum()))
    flow = pd.DataFrame(flow, columns=["requirement", "patients", "pCR", "non-pCR"])
    sites = series.groupby("patient")["site"].first()
    return patients[keep].join(sites), flow


def select_downloads(cohort, series):
    """Keep the needed scans, with one T2-weighted series per visit (matching position, then water image, first)."""
    df = series[series["patient"].isin(cohort.index)].dropna(subset="scan")
    t2 = df[df["scan"].eq("T2W")]
    priority = 2 * t2["uid"].isin(MATCHING_T2) + t2["description"].str.contains("water", case=False)
    t2 = t2.loc[priority.sort_values(ascending=False, kind="stable").index].drop_duplicates(["patient", "visit"])
    return pd.concat([df[df["scan"].ne("T2W")], t2])


def main():
    paths = load_config()["paths"]
    patients = load_patients(paths["raw"] / "acrin6698_patients.xlsx")
    series = load_series(paths["raw"] / "acrin6698_series.xlsx")
    cohort, flow = select_cohort(patients, series)
    downloads = select_downloads(cohort, series)

    cohort.to_csv(paths["processed"] / "cohort.csv")
    downloads.to_csv(paths["processed"] / "downloads.csv", index=False)

    print(flow.to_string(index=False))
    for column in ("site", "subtype"):
        print("\n" + pd.crosstab(cohort[column].fillna("Missing"), cohort["pcr"], margins=True).to_string())
    print("\nDownload size (GB)")
    print((downloads.groupby("scan")["bytes"].sum() / 1e9).round(1).to_string())
    print(f"Total {downloads['bytes'].sum() / 1e9:.1f}")


if __name__ == "__main__":
    main()
