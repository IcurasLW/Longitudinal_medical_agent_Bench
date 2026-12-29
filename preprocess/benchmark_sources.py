"""Read the local MIMIC exports and stage only candidate patients."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime
from pathlib import Path
import random
import sqlite3
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from extract_sample_patients import (  # noqa: E402
    ICU_VASOPRESSOR_ITEMS,
    ICU_VENT_PROC_ITEMS,
    ICU_VITAL_ITEMS,
    KEY_LAB_ITEMS,
    cxr_report_path,
    discover_paths,
    format_ecg_intervals,
    open_maybe_gz,
    parse_cxr_dt,
    parse_radiology_report_sections,
)


LAB_ITEMS = {
    **{item: (name.split(" (")[0], unit) for item, (name, unit) in KEY_LAB_ITEMS.items()},
    50803: ("Bicarbonate", "mEq/L"),
    50824: ("Sodium", "mEq/L"),
    51756: ("WBC", "K/uL"),
    52452: ("Potassium", "mEq/L"),
    52455: ("Sodium", "mEq/L"),
    52623: ("Sodium", "mEq/L"),
}
VASO_ITEMS = {item: name for item, name in ICU_VASOPRESSOR_ITEMS.items() if name != "Dobutamine"}
VASO_ITEMS[229631] = "Phenylephrine"
VENT_ITEMS = ICU_VENT_PROC_ITEMS
VITAL_ITEMS = {item: info for item, info in ICU_VITAL_ITEMS.items() if info[0] != "Ventilator Mode"}
AIRWAY_ITEMS = {224832, 226429}
ECG_REPORTS = tuple(f"report_{i}" for i in range(18))
CXR_FIELDS = ("study_id", "charttime", "view_position", "image_paths")

# Projection and item filters are applied while streaming, before staging on disk.
SOURCE_COLUMNS = {
    "patients": "gender anchor_age dod",
    "admissions": "hadm_id admittime dischtime admission_type admission_location hospital_expire_flag",
    "transfers": "hadm_id careunit intime outtime",
    "diagnoses_icd": "hadm_id seq_num icd_code icd_version",
    "procedures_icd": "hadm_id seq_num chartdate icd_code icd_version",
    "icustays": "hadm_id stay_id first_careunit last_careunit intime outtime",
    "labevents": "labevent_id hadm_id itemid charttime storetime value valuenum valueuom ref_range_lower ref_range_upper",
    "prescriptions": "hadm_id pharmacy_id starttime stoptime drug_type drug dose_val_rx dose_unit_rx doses_per_24_hrs route",
    "pharmacy": "hadm_id pharmacy_id frequency doses_per_24_hrs",
    "inputevents": "hadm_id stay_id itemid starttime statusdescription amount rate",
    "procedureevents": "hadm_id stay_id itemid starttime statusdescription",
    "chartevents": "hadm_id stay_id itemid charttime storetime value valuenum valueuom",
    "cxr_metadata": "study_id dicom_id ViewPosition StudyDate StudyTime",
    "cxr_chexpert": "",
    "ecg_records": "study_id ecg_time path",
    "ecg_measurements": "study_id ecg_time rr_interval p_onset qrs_onset qrs_end t_end p_axis qrs_axis t_axis "
    + " ".join(ECG_REPORTS),
}
ITEM_FILTERS = {
    "inputevents": VASO_ITEMS,
    "procedureevents": VENT_ITEMS,
    "chartevents": VITAL_ITEMS.keys() | AIRWAY_ITEMS,
}


def source_paths(root):
    paths = discover_paths(root)
    ehr = root / "EHR" if (root / "EHR").is_dir() else root
    paths["pharmacy"] = next((p for p in (ehr / "hosp/pharmacy.csv", ehr / "hosp/pharmacy.csv.gz") if p.is_file()), None)
    return paths


def date(value):
    return datetime.fromisoformat(value) if value else None


def rows(path):
    with open_maybe_gz(path) as source:
        yield from csv.DictReader(source)


def candidate_order(paths, seed, prioritize_modalities):
    valid_admissions = Counter(
        int(row["subject_id"]) for row in rows(paths["admissions"])
        if row["admittime"] and row["dischtime"]
    )
    for sid in list(valid_admissions):
        if valid_admissions[sid] < 2:
            del valid_admissions[sid]
    icu = {int(row["subject_id"]) for row in rows(paths["icustays"]) if row["intime"]}
    cxr, ecg = defaultdict(set), defaultdict(set)
    for row in rows(paths["cxr_metadata"]):
        sid = int(row["subject_id"])
        if sid in valid_admissions and row["StudyDate"] and row["StudyTime"] and len(cxr[sid]) < 2:
            cxr[sid].add((row["StudyDate"], row["StudyTime"]))
    for row in rows(paths["ecg_records"]):
        sid = int(row["subject_id"])
        if sid in valid_admissions and row["ecg_time"] and row["path"] and len(ecg[sid]) < 2:
            ecg[sid].add(row["ecg_time"])
    candidates = [
        sid for sid in sorted(valid_admissions)
        if len(cxr[sid]) + len(ecg[sid]) > 0 and max(len(cxr[sid]), len(ecg[sid])) >= 2
        and sum((sid in icu, bool(cxr[sid]), bool(ecg[sid]))) >= 2
    ]
    random.Random(seed).shuffle(candidates)
    if prioritize_modalities:
        candidates.sort(key=lambda sid: (sum((sid in icu, bool(cxr[sid]), bool(ecg[sid]))),
                                         min(len(cxr[sid]), len(ecg[sid]))), reverse=True)
    return candidates


def stage_table(path, key, subject_ids, database):
    columns = ["subject_id", *SOURCE_COLUMNS[key].split()]
    if key == "cxr_chexpert":
        with open_maybe_gz(path) as source:
            columns = next(csv.reader(source))
    item_ids = pa.array(list(ITEM_FILTERS[key]), type=pa.int64()) if key in ITEM_FILTERS else None
    column_types = dict.fromkeys(columns, pa.string())
    column_types["subject_id"] = pa.int64()
    if item_ids is not None:
        column_types["itemid"] = pa.int64()
    with sqlite3.connect(database) as db:
        db.execute(f"CREATE TABLE records ({', '.join(columns)})" if key != "cxr_chexpert" else
                   'CREATE TABLE records (' + ', '.join(f'"{name}"' for name in columns) + ')')
        insert = f"INSERT INTO records VALUES ({', '.join('?' for _ in columns)})"
        with pacsv.open_csv(
            path,
            read_options=pacsv.ReadOptions(block_size=8 << 20),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(include_columns=columns, column_types=column_types),
        ) as stream:
            for batch in stream:
                matches = pc.is_in(batch["subject_id"], value_set=subject_ids)
                if item_ids is not None:
                    matches = pc.and_(matches, pc.is_in(batch["itemid"], value_set=item_ids))
                selected = batch.filter(matches)
                if selected.num_rows:
                    db.executemany(insert, zip(*(column.to_pylist() for column in selected.columns)))
        db.execute("CREATE INDEX by_subject ON records (subject_id)")


def stage_sources(paths, candidate_ids, cache):
    subject_ids = pa.array(candidate_ids, type=pa.int64())
    tables = sorted((key for key in SOURCE_COLUMNS if paths[key]), key=lambda key: paths[key].stat().st_size, reverse=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        stages = {pool.submit(stage_table, paths[key], key, subject_ids, cache / f"{key}.sqlite"): key for key in tables}
        for future in as_completed(stages):
            key = stages[future]
            try:
                future.result()
            except pa.ArrowException:
                raise RuntimeError(f"Unable to read source CSV {key}") from None
            print(f"Source ready: {key}", flush=True)


@contextmanager
def patient_reader(cache):
    with ExitStack() as stack:
        tables = {}
        for key in SOURCE_COLUMNS:
            path = cache / f"{key}.sqlite"
            if path.is_file():
                db = stack.enter_context(closing(sqlite3.connect(path)))
                db.row_factory = sqlite3.Row
                tables[key] = db

        def read(subject_id):
            result = dict.fromkeys(SOURCE_COLUMNS, ())
            for key, db in tables.items():
                records = db.execute("SELECT * FROM records WHERE subject_id = ?", (subject_id,))
                result[key] = [dict(record) for record in records]
            return result

        yield read


def study_time(row):
    return parse_cxr_dt(row["StudyDate"], row["StudyTime"]) if row["StudyTime"] else None


def image_only(study):
    return {key: study[key] for key in CXR_FIELDS}


def cxr_studies(data, paths, root, sid):
    studies = {}
    for row in data["cxr_metadata"]:
        timestamp = study_time(row)
        study_id = row["study_id"]
        patient_dir = f"p{str(sid)[:2]}/p{sid}/s{study_id}"
        image = paths["cxr_files_dir"] / patient_dir / f"{row['dicom_id']}.jpg"
        if timestamp is None or not image.is_file():
            continue
        study = studies.setdefault(study_id, {"study_id": study_id, "charttime": timestamp,
                                              "view_position": [], "image_paths": []})
        study["charttime"] = max(study["charttime"], timestamp)
        study["view_position"].append(row["ViewPosition"] or None)
        study["image_paths"].append(str(image.relative_to(root)))
    labels = {row["study_id"]: row for row in data["cxr_chexpert"]}
    for study_id, study in studies.items():
        report = cxr_report_path(paths["cxr_report_dir"], sid, study_id)
        text = report.read_text(encoding="utf-8", errors="replace") if report else None
        study["report_available_at"] = None
        study["cxr_report"] = {"text": text, **parse_radiology_report_sections(text)} if text else None
        study["chexpert"] = {
            key: int(float(value)) for key, value in labels.get(study_id, {}).items()
            if key not in {"subject_id", "study_id"} and value
        }
    return sorted(studies.values(), key=lambda row: (row["charttime"], row["study_id"]))


def ecg_studies(data, paths, root):
    records = {}
    ecg_dir = paths["ecg_records"].parent
    for row in data["ecg_records"]:
        base = ecg_dir / row["path"]
        timestamp = date(row["ecg_time"])
        if timestamp and base.with_suffix(".hea").is_file() and base.with_suffix(".dat").is_file():
            records[row["study_id"]] = {
                "study_id": row["study_id"], "ecg_time": timestamp, "waveform_path": str(base.relative_to(root)),
                "intervals": format_ecg_intervals({}), **dict.fromkeys(ECG_REPORTS),
            }
    for row in data["ecg_measurements"]:
        record = records.get(row["study_id"])
        if record and date(row["ecg_time"]) == record["ecg_time"]:
            record["intervals"] = format_ecg_intervals(row)
            record.update({field: row[field].strip() or None for field in ECG_REPORTS})
    return sorted(records.values(), key=lambda row: (row["ecg_time"], row["study_id"]))
