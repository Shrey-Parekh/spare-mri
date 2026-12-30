import pandas as pd

from spare_mri.cohort import MATCHING_T2, SCANS, select_cohort, select_downloads

NAMES = {
    "ADC": "ACRIN-6698: ADC: from S7: bVals=0,100,600,800",
    "DWI": "ACRIN-6698: DWI TRACE: from S7: bVals=0,100,600,800",
    "MASK": "ACRIN-6698: DWI MASK: from S7: Whole Tumor Manual",
    "DCE": "ISPY2: VOLSER: uni-lateral cropped: original DCE",
    "T2W": "ISPY2: Ax T2 FSE FS",
}


def make_series(patient, skip=()):
    return [
        {"patient": patient, "site": "A", "visit": v, "scan": s, "description": NAMES[s], "uid": f"{v}-{s}", "bytes": 1}
        for v in ("V0", "V1")
        for s in SCANS
        if (v, s) not in skip
    ]


def make_patient(**changes):
    return {"V0": 1, "V1": 1, "qc_V0": "PASS", "qc_V1": "PASS", "pcr": "pCR"} | changes


def test_each_requirement_removes_the_right_patient():
    patients = pd.DataFrame.from_dict(
        {
            "good": make_patient(),
            "one_visit": make_patient(V1=0),
            "no_pcr": make_patient(pcr=None),
            "failed_qc": make_patient(qc_V1="FAIL"),
            "no_adc": make_patient(),
            "no_t2": make_patient(),
            "no_dce": make_patient(),
        },
        orient="index",
    )
    skip = {"no_adc": [("V1", "ADC")], "no_t2": [("V0", "T2W")], "no_dce": [("V1", "DCE")]}
    series = pd.DataFrame([row for p in patients.index for row in make_series(p, skip.get(p, ()))])
    cohort, flow = select_cohort(patients, series)
    assert list(cohort.index) == ["good"]
    assert flow["patients"].tolist() == [7, 6, 5, 4, 3, 2, 1]


def test_scan_names_match_only_their_own_type():
    names = pd.Series(NAMES)
    for scan, pattern in SCANS.items():
        assert names.index[names.str.contains(pattern, case=False)].tolist() == [scan]
    unwanted = pd.Series(
        ["ISPY2: Fat:T2fseidealarc_BP", "ISPY2: COR T2 STIR ASSET", "ISPY2: T1 FS DYN SENSE 5", "ACRIN-6698: Ax T2 DWI BILATERAL PRE b-800"]
    )
    assert not unwanted.str.contains(SCANS["T2W"], case=False).any()


def test_download_keeps_one_t2_per_visit_and_prefers_matching_then_water():
    series = pd.DataFrame(make_series("good"))
    water = {**series[series["scan"].eq("T2W")].iloc[0], "description": "ISPY2: WATER:T2fseidealarc_BP"}
    matching = {**series[series["scan"].eq("T2W")].iloc[1], "uid": MATCHING_T2[0]}
    series = pd.concat([series, pd.DataFrame([water, {**water, "visit": "V1"}, matching])], ignore_index=True)
    t2 = select_downloads(pd.DataFrame(index=["good"]), series).query("scan == 'T2W'").set_index("visit")
    assert len(t2) == 2
    assert "WATER" in t2.loc["V0", "description"]
    assert t2.loc["V1", "uid"] == MATCHING_T2[0]
