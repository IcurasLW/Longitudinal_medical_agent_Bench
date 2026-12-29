#!/usr/bin/env python3
"""Build a local, visit-indexed MIMIC-IV longitudinal benchmark."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory, mkdtemp

import pyarrow as pa
import pyarrow.parquet as pq

from .benchmark_rules import (
    CCSR_NAMES, CLUE_BLOCKLIST, STRATA, SYMPTOMS, T1_MASKS, decision_time, icd_labels,
    medication_actions, number, observation_window, qa_truth, snapshot, tail_meds,
)
from .benchmark_sources import (
    AIRWAY_ITEMS, LAB_ITEMS, VASO_ITEMS, VENT_ITEMS, VITAL_ITEMS, candidate_order, cxr_studies,
    date, ecg_studies, image_only, patient_reader, rows, source_paths, stage_sources,
)
from .verify_benchmark import verify_benchmark


DEFAULT_DATA = Path("/home/a1866823/Project/Dataset/MIMIC-IV")
DEFAULT_OUT = Path("/hpcfs/users/a1866823/project/Datasets/mimic-iv_longitudinal_agentic_datasets")
ICU_UNIT = re.compile(r"\b(?:\w*ICU|CCU)\b|intensive care unit|coronary care unit", re.I)
TRANSIT_UNIT = re.compile(r"emergency|post anesthesia|pacu|operating room", re.I)
ELECTIVE = {"ELECTIVE", "SURGICAL SAME DAY ADMISSION"}
INVALID_STATUS = {"rewritten", "cancelled", "canceled"}
INVALID_RESULT = re.compile(r"^(?:cancel(?:l?ed)?|unable to|error|specimen (?:clotted|hemolyzed)|not performed)", re.I)
RATIOS = {"train": 0.60, "val": 0.15, "test": 0.25}


def write_json(path, payload):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, allow_nan=False, indent=2,
                  default=lambda stamp: stamp.isoformat(sep=" ", timespec="microseconds"))
        handle.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def find_ccsr(root, ehr_hosp):
    mapping = defaultdict(set)
    for folder in dict.fromkeys((root, ehr_hosp)):
        for file in sorted(folder.iterdir()):
            if "ccsr" not in file.name.lower() or not file.name.lower().endswith((".csv", ".csv.gz")):
                continue
            for row in rows(file):
                cleaned = {key.strip(" '\ufeff").upper(): value.strip(" '") for key, value in row.items() if key and value}
                code = cleaned.get("ICD-10-CM CODE", "").upper().replace(".", "")
                if code:
                    mapping[code].update(CCSR_NAMES[value.lower()] for key, value in cleaned.items()
                                         if key.startswith("CCSR CATEGORY") and "DESCRIPTION" in key and value.lower() in CCSR_NAMES)
    return {code: labels for code, labels in mapping.items() if labels}


def grouped(records):
    groups = defaultdict(list)
    for row in records:
        if row["hadm_id"]:
            groups[int(row["hadm_id"])].append(row)
    return groups


def attach_to_visits(records, visits, time_key):
    """Prefer an actual admission interval, then the next admission's ED window."""
    stays = defaultdict(list)
    outside = []
    admits = [visit["admittime"] for visit in visits]
    by_id = {visit["hadm_id"]: visit for visit in visits}
    for record in records:
        stamp = record[time_key]
        hadm = record.get("source_hadm_id")
        if hadm is not None:
            visit = by_id.get(hadm)
        else:
            pos = bisect_right(admits, stamp)
            visit = next((v for v in reversed(visits[:pos]) if stamp <= v["dischtime"]), None)
            if visit is None and pos < len(visits):
                visit = visits[pos]
        if visit and observation_window(visit["admittime"]) <= stamp <= visit["dischtime"]:
            stays[visit["hadm_id"]].append(record)
        else:
            outside.append(record)
    return stays, outside


def normalized_lab(row, chart, stored):
    item, value = int(row["itemid"]), number(row["valuenum"])
    if item not in LAB_ITEMS or value is None or value < 0:
        return None
    name, unit = LAB_ITEMS[item]
    reported = row["valueuom"].strip().lower().replace("µ", "u").replace("μ", "u").replace(" ", "")
    units = {
        "Creatinine": {"umol/l": 1 / 88.4}, "BUN": {"mmol/l": 2.801},
        "Hemoglobin": {"g/l": 0.1}, "WBC": {"10^3/ul": 1, "10*3/ul": 1, "k/mm3": 1, "10^9/l": 1, "#/ul": 0.001},
        "Lactate": {"meq/l": 1, "mg/dl": 1 / 9.009},
        "NT-proBNP": {"ng/l": 1}, "Troponin-T": {"ng/l": 0.001}, "Troponin-I": {"ng/l": 0.001},
    }
    factor = 1 if reported == unit.lower() or (unit == "mEq/L" and reported == "mmol/l") else units.get(name, {}).get(reported)
    if factor is None:
        return None
    low, high = number(row["ref_range_lower"]), number(row["ref_range_upper"])
    return {
        "name": name, "value": round(value * factor, 6), "unit": unit,
        "ref_low": round(low * factor, 6) if low is not None else None,
        "ref_high": round(high * factor, 6) if high is not None else None,
        "itemid": item, "event_id": int(row["labevent_id"]), "source_hadm_id": int(row["hadm_id"]) if row["hadm_id"] else None,
        "charttime": chart, "storetime": stored, "available_at": max(chart, stored or chart),
    }


def lab_records(source):
    records = []
    for row in source:
        chart, stored = date(row["charttime"]), date(row["storetime"])
        result = row["value"].strip()
        if chart is None or (not result and not row["valuenum"]) or INVALID_RESULT.match(result):
            continue
        lab = normalized_lab(row, chart, stored)
        if lab is None:
            lab = {"itemid": int(row["itemid"]), "event_id": int(row["labevent_id"]),
                   "source_hadm_id": int(row["hadm_id"]) if row["hadm_id"] else None, "charttime": chart,
                   "storetime": stored, "available_at": max(chart, stored or chart)}
        records.append(lab)
    return sorted(records, key=lambda row: (row["charttime"], row["available_at"], row["event_id"]))


def extrema(records):
    return {"min": min(records, key=lambda row: row["value"]), "max": max(records, key=lambda row: row["value"])}


def lab_trajectories(labs, discharge):
    available = defaultdict(list)
    for lab in labs:
        if lab["available_at"] <= discharge:
            available[lab["name"]].append(lab)
    return {name: {"first": values[0], **extrema(values), "last": values[-1], "n": len(values)}
            for name, values in sorted(available.items())}


def coded_rows(records, titles, procedure=False):
    result = []
    for row in records:
        raw_code = row["icd_code"]
        version = int(row["icd_version"])
        code = {"icd_code": raw_code, "icd_version": version, "seq_num": int(row["seq_num"]),
                "long_title": titles.get((raw_code, version), raw_code)}
        if procedure:
            code["chartdate"] = row["chartdate"] or None
        result.append(code)
    return sorted(result, key=lambda row: (row["seq_num"], row["icd_code"]))


def acute_events(source, hid, visit):
    window, discharge = observation_window(visit["admittime"]), visit["dischtime"]
    units = sorted((date(row["intime"]), row["careunit"]) for row in source["transfers"][hid]
                   if row["intime"] and row["careunit"] and window <= date(row["intime"]) <= discharge)
    times = {stamp for stamp, unit in units if ICU_UNIT.search(unit)}
    times.update(date(row["intime"]) for row in source["icustays"][hid]
                 if row["intime"] and window <= date(row["intime"]) <= discharge)
    first_careunit = next((unit for _, unit in units if not TRANSIT_UNIT.search(unit)), None)
    elective_direct = visit["admission_type"] in ELECTIVE and bool(first_careunit and ICU_UNIT.search(first_careunit))
    interventions, airway_status = [], []
    for table, items in (("inputevents", VASO_ITEMS), ("procedureevents", VENT_ITEMS)):
        for row in source[table][hid]:
            start = date(row["starttime"])
            if start is None or not window <= start <= discharge or row["statusdescription"].lower() in INVALID_STATUS:
                continue
            if table == "inputevents" and not any((number(row[field]) or 0) > 0 for field in ("amount", "rate")):
                continue
            interventions.append({"kind": items[row["itemid"]], "source": table, "starttime": start, "stay_id": int(row["stay_id"])})
    for row in source["chartevents"][hid]:
        if row["itemid"] in AIRWAY_ITEMS and row["value"].lower().strip() in {"oral", "nasal", "oral ett", "nasal ett"}:
            at = date(row["charttime"])
            if at and window <= at <= discharge:
                airway_status.append({"kind": "Documented endotracheal tube", "source": "chartevents", "starttime": at,
                                      "stay_id": int(row["stay_id"])})
    return sorted(times), sorted(interventions, key=lambda row: row["starttime"]), sorted(airway_status, key=lambda row: row["starttime"]), elective_direct


def icu_summaries(source, hid, release, interventions, airway):
    vitals = defaultdict(lambda: defaultdict(list))
    for row in source["chartevents"][hid]:
        if row["itemid"] in VITAL_ITEMS and row["charttime"]:
            chart, stored = date(row["charttime"]), date(row["storetime"])
            val = number(row["valuenum"])
            if max(chart, stored or chart) <= release and val is not None:
                name, unit = VITAL_ITEMS[row["itemid"]]
                vitals[int(row["stay_id"])][name].append({"value": val, "unit": row["valueuom"] or unit,
                                                         "charttime": chart, "storetime": stored})
    summary = []
    for row in source["icustays"][hid]:
        start = date(row["intime"])
        if start is None or start > release:
            continue
        end = min(date(row["outtime"]) or release, release)
        sid = int(row["stay_id"])
        summary.append({"stay_id": sid, "intime": start, "outtime": end,
                        "hours": round((end - start).total_seconds() / 3600, 3),
                        "first_careunit": row["first_careunit"], "last_careunit": row["last_careunit"],
                        "critical_interventions": [event for event in interventions + airway if event["stay_id"] == sid],
                        "vital_extrema": {name: extrema(inside) for name, records in sorted(vitals[sid].items())
                                          if (inside := [record for record in records if start <= record["charttime"] <= end])}})
    return sorted(summary, key=lambda row: row["intime"])


def organ_events(labs, cutoff, prior_trajectories):
    first_creatinine = next((lab for lab in labs if lab["name"] == "Creatinine"), None)
    previous = prior_trajectories.get("Creatinine", {}).get("last")
    triggers = {}
    observed = False
    for lab in labs:
        if lab["charttime"] <= cutoff:
            continue
        name, value = lab["name"], lab["value"]
        if name in {"Potassium", "Lactate"}:
            observed = True
            threshold = 5.5 if name == "Potassium" else 2.5
            if value >= threshold:
                triggers.setdefault(name, {"result": lab, "threshold": threshold})
        elif name == "Creatinine":
            baselines = [base for base in (first_creatinine, previous)
                         if base and base["charttime"] < lab["charttime"] and base["value"] > 0]
            observed |= bool(baselines)
            for baseline in baselines:
                if round(value - baseline["value"], 6) >= 0.3 or value >= round(1.5 * baseline["value"], 6):
                    triggers.setdefault(name, {"result": lab, "baseline": baseline})
    return list(triggers.values()), observed


def diagnosis_masks(active, diagnoses, prior):
    scored = active and bool(diagnoses)
    return {"t2": scored, "t2_transition": scored and bool(prior and prior["diagnoses"])}


def patient_profile(sid, data, paths, root, dictionaries):
    if not data["patients"]:
        return None
    patient = data["patients"][0]
    admissions = sorted(({**row, "hadm_id": int(row["hadm_id"]), "admittime": date(row["admittime"]),
                          "dischtime": date(row["dischtime"])} for row in data["admissions"]
                         if row["admittime"] and row["dischtime"] and row["admittime"] <= row["dischtime"]),
                        key=lambda row: (row["admittime"], row["hadm_id"]))
    cxr, ecg = cxr_studies(data, paths, root, sid), ecg_studies(data, paths, root)
    if max(len({rec["charttime"] for rec in cxr}), len({rec["ecg_time"] for rec in ecg})) < 2 or sum(
        (any(row["intime"] for row in data["icustays"]), bool(cxr), bool(ecg))
    ) < 2:
        return None
    inpatient_cxr, outside_cxr = attach_to_visits(cxr, admissions, "charttime")
    inpatient_ecg, outside_ecg = attach_to_visits(ecg, admissions, "ecg_time")
    inpatient_labs, _ = attach_to_visits(lab_records(data["labevents"]), admissions, "charttime")
    source = {key: grouped(data[key]) for key in ("transfers", "icustays", "inputevents", "procedureevents",
              "chartevents", "diagnoses_icd", "procedures_icd", "prescriptions", "pharmacy")}
    dx_titles, proc_titles, ccsr = dictionaries
    last_observed = max([*(row["dischtime"] for row in admissions), *(row["charttime"] for row in cxr),
                         *(row["ecg_time"] for row in ecg), date(patient["dod"]) or datetime.min])
    inputs = {
        "patient_meta": {"subject_id": sid, "gender": patient["gender"], "anchor_age": int(patient["anchor_age"]), "split": None},
        "outpatient_records": {"cxr": outside_cxr, "ecg": outside_ecg}, "visits": [],
    }
    truth = {"subject_id": sid, "split": None, "visits": []}
    strata = Counter()
    for index, visit in enumerate(admissions):
        hid, admit, discharge = visit["hadm_id"], visit["admittime"], visit["dischtime"]
        icu, interventions, airway, elective = acute_events(source, hid, visit)
        cutoff = decision_time(admit, icu, interventions + airway)
        all_labs = inpatient_labs[hid]
        in_window = [row for row in all_labs if row["available_at"] <= cutoff]
        core_labs = [row for row in all_labs if "name" in row]
        first_labs = {}
        for lab in in_window:
            if "name" in lab:
                first_labs.setdefault(lab["name"], lab)
        visible_cxr = [study for study in inpatient_cxr[hid] if study["charttime"] <= cutoff]
        visible_ecg = [study for study in inpatient_ecg[hid] if study["ecg_time"] <= cutoff]
        prior = inputs["visits"][-1]["completed_visit_summary"] if index else None
        prior = prior if prior and prior["available_after"] <= cutoff else None
        has_labs = bool(in_window)
        eligible = has_labs and cutoff < discharge
        active = index > 0 and eligible
        start_days = round((admit - prior["available_after"]).total_seconds() / 86400, 4) if prior else None
        visit_meta = {"visit_idx": index + 1, "hadm_id": hid, "admittime": admit, "t_cut": cutoff,
                      "admission_type": visit["admission_type"], "admission_location": visit["admission_location"],
                      "days_since_last_discharge": start_days, "is_index_visit": index == 0, "eval_eligible": eligible}
        diagnosis = coded_rows(source["diagnoses_icd"][hid], dx_titles)
        categories, explicit_acuity = icd_labels(diagnosis, ccsr)
        strata.update(categories & set(STRATA))
        pharmacies = {row["pharmacy_id"]: row for row in source["pharmacy"][hid]}
        meds = tail_meds(source["prescriptions"][hid], pharmacies, hid, admit, discharge)
        completed = {"available_after": discharge, "diagnoses": diagnosis,
                     "procedures": coded_rows(source["procedures_icd"][hid], proc_titles, procedure=True),
                     "lab_trajectories": lab_trajectories(core_labs, discharge), "tail_meds": meds,
                     "icu": icu_summaries(source, hid, discharge, interventions, airway),
                     "cxr": inpatient_cxr[hid], "ecg": inpatient_ecg[hid]}
        witness = ({key: in_window[0][key] for key in ("itemid", "event_id", "source_hadm_id", "charttime", "storetime", "available_at")}
                   if has_labs else None)
        inputs["visits"].append({
            "visit_meta": visit_meta,
            "current_input": {"chief_clue": None, "prior_tail_meds": prior["tail_meds"] if prior else [],
                              "labs": list(first_labs.values()), "cxr": [image_only(study) for study in visible_cxr], "ecg": visible_ecg,
                              "lab_observation": {"n": len(in_window), "storetime_fallback_n": sum(r["storetime"] is None for r in in_window),
                                                  "witness": witness}},
            "completed_visit_summary": completed,
        })
        next_admit = admissions[index + 1]["admittime"] if index + 1 < len(admissions) else None
        survived = visit["hospital_expire_flag"] == "0"
        readmitted = bool(survived and next_admit and timedelta() < next_admit - discharge <= timedelta(days=30))
        followup = bool(next_admit and next_admit > discharge) or last_observed >= discharge + timedelta(days=30)
        decomp, organ_observed = organ_events(core_labs, cutoff, prior["lab_trajectories"] if prior else {})
        previous_categories = set(truth["visits"][-1]["task2"]["all_categories"]) if prior else set()
        actions, med_evidence = medication_actions(prior["tail_meds"], meds) if prior else ({}, {})
        questions = qa_truth(snapshot(inputs, index + 1), visible_cxr[0] if visible_cxr else None) if active else []
        candidate_clue = None
        if visible_cxr and (report := visible_cxr[0]["cxr_report"]):
            indication = re.search(r"(?im)^\s*INDICATION\s*:\s*([^\n]+)", report["text"])
            if indication and not CLUE_BLOCKLIST.search(indication[1]):
                candidate_clue = [name for name, pattern in SYMPTOMS.items() if re.search(pattern, indication[1], re.I)] or None
        truth["visits"].append({
            "visit_idx": index + 1, "hadm_id": hid, "t_cut": cutoff,
            "task_mask": {"t1_icu": active and not elective, "t1_intervention": active and not elective and (bool(interventions) or not airway),
                          "t1_readmission": active and survived and followup, "t1_organ": active and organ_observed,
                          **diagnosis_masks(active, diagnosis, prior),
                          "t3": active and bool(actions) and bool(source["prescriptions"][hid])
                          and bool(prior and source["prescriptions"][admissions[index - 1]["hadm_id"]]),
                          "t4": active and any(question["scored"] for question in questions)},
            "task1": {"icu_escalation": any(at > cutoff for at in icu),
                      "critical_intervention": any(event["starttime"] > cutoff for event in interventions),
                      "readmission_30d": readmitted, "organ_decompensation": bool(decomp)},
            "task1_evidence": {"icu_times": icu, "interventions": interventions, "airway_status": airway,
                               "elective_direct_icu": elective, "organ_triggers": decomp, "organ_observed": organ_observed,
                               "readmission": {"survived": survived, "dischtime": discharge, "next_admittime": next_admit,
                                               "last_observed_at": last_observed, "followup_observable": followup}},
            "task2": {"all_categories": sorted(categories),
                      "transition_acute_categories": sorted(categories - previous_categories | explicit_acuity)
                      if prior and prior["diagnoses"] else []},
            "task3": {"medication_actions": actions, "evidence": med_evidence},
            "task4": questions,
            "current_radiology": visible_cxr,
            "reviewer_indication": candidate_clue,
        })
    if sum(v["visit_meta"]["eval_eligible"] for v in inputs["visits"]) < 2:
        return None
    condition = max(STRATA, key=strata.__getitem__) if strata else "Other"
    n = len(admissions)
    bucket = "2" if n == 2 else "3-4" if n <= 4 else ">=5"
    return inputs, truth, (condition, bucket)


def split_subjects(cohort, seed):
    groups = defaultdict(list)
    for sid, stratum in sorted(cohort.items()):
        groups[stratum].append(sid)
    targets = {key: len(cohort) * ratio for key, ratio in RATIOS.items()}
    capacities = {key: int(total) for key, total in targets.items()}
    remainder = len(cohort) - sum(capacities.values())
    for key in sorted(RATIOS, key=lambda split: targets[split] - capacities[split], reverse=True)[:remainder]:
        capacities[key] += 1
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    splits = {key: [] for key in RATIOS}
    for stratum in order:
        subjects = groups[stratum]
        rng.shuffle(subjects)
        observed = Counter()
        for sid in subjects:
            assigned = max((key for key in RATIOS if len(splits[key]) < capacities[key]),
                           key=lambda key: (len(subjects) * RATIOS[key] - observed[key], capacities[key] - len(splits[key])))
            splits[assigned].append(sid)
            observed[assigned] += 1
    return {key: sorted(ids) for key, ids in splits.items()}


MASK_FIELDS = (*T1_MASKS.values(), "t2", "t2_transition", "t3", "t4")
MANIFEST_SCHEMA = pa.schema([
    ("subject_id", pa.int64()), ("hadm_id", pa.int64()), ("visit_idx", pa.int32()), ("split", pa.string()),
    ("disease_stratum", pa.string()), ("admission_count_bucket", pa.string()), ("admittime", pa.timestamp("us")),
    ("t_cut", pa.timestamp("us")), ("is_index_visit", pa.bool_()), ("eval_eligible", pa.bool_()),
    ("task_mask", pa.struct([(key, pa.bool_()) for key in MASK_FIELDS])), ("labs_n", pa.int32()),
    ("core_labs_n", pa.int32()), ("lab_storetime_fallback_n", pa.int32()),
    ("cxr_n", pa.int32()), ("ecg_n", pa.int32()), ("icu_stays_n", pa.int32()),
])


def manifest_rows(patient, truth, stratum, split):
    for visit, gt in zip(patient["visits"], truth["visits"]):
        meta, current = visit["visit_meta"], visit["current_input"]
        yield {"subject_id": patient["patient_meta"]["subject_id"], "split": split,
               "disease_stratum": stratum[0], "admission_count_bucket": stratum[1],
               "hadm_id": meta["hadm_id"], "visit_idx": meta["visit_idx"], "admittime": date(meta["admittime"]),
               "t_cut": date(meta["t_cut"]), "is_index_visit": meta["is_index_visit"], "eval_eligible": meta["eval_eligible"],
               "task_mask": gt["task_mask"], "labs_n": current["lab_observation"]["n"], "core_labs_n": len(current["labs"]),
               "lab_storetime_fallback_n": current["lab_observation"]["storetime_fallback_n"],
               "cxr_n": len(current["cxr"]), "ecg_n": len(current["ecg"]), "icu_stays_n": len(visit["completed_visit_summary"]["icu"])}


def finalize(draft, cohort, seed):
    splits = split_subjects(cohort, seed)
    write_json(draft / "splits.json", splits)
    case_scores = {}
    with pq.ParquetWriter(draft / "manifest.parquet", MANIFEST_SCHEMA) as parquet:
        batch = []
        for split, subjects in splits.items():
            for sid in subjects:
                input_file, gt_file = draft / "inputs" / f"p_{sid}.json", draft / "ground_truth" / f"p_{sid}_gt.json"
                patient, truth = read_json(input_file), read_json(gt_file)
                patient["patient_meta"]["split"] = truth["split"] = split
                write_json(input_file, patient)
                write_json(gt_file, truth)
                batch.extend(manifest_rows(patient, truth, cohort[sid], split))
                case_scores[sid] = case_features(patient, truth)
                if len(batch) >= 512:
                    parquet.write_table(pa.Table.from_pylist(batch, schema=MANIFEST_SCHEMA))
                    batch.clear()
        if batch:
            parquet.write_table(pa.Table.from_pylist(batch, schema=MANIFEST_SCHEMA))
    write_case_examples(draft, case_scores)


def build(data_dir, out_dir, pilot_n, max_patients, seed, work_dir=None):
    paths = source_paths(data_dir)
    ccsr = find_ccsr(data_dir, paths["diagnoses_icd"].parent)
    dx_titles, proc_titles = (
        {(row["icd_code"], int(row["icd_version"])): row["long_title"] for row in rows(paths[key])}
        for key in ("d_icd_diagnoses", "d_icd_procedures")
    )
    dictionaries = dx_titles, proc_titles, ccsr
    limit = min(value for value in (pilot_n, max_patients) if value is not None) if pilot_n or max_patients else None
    candidates = candidate_order(paths, seed, pilot_n is not None)
    cohort, examined = {}, 0
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mimic-bench-build-", dir=out_dir.parent) as workspace:
        draft = Path(workspace) / "benchmark"
        (draft / "inputs").mkdir(parents=True)
        (draft / "ground_truth").mkdir()
        offset = 0
        while offset < len(candidates) and (limit is None or len(cohort) < limit):
            batch_size = max(50, (limit - len(cohort)) * 3) if limit else len(candidates)
            batch = candidates[offset:offset + batch_size]
            offset += len(batch)
            print(f"Streaming source records for {len(batch)} indexed candidates", flush=True)
            with TemporaryDirectory(prefix="mimic-bench-sources-", dir=work_dir) as stage:
                cache = Path(stage)
                stage_sources(paths, batch, cache)
                examined += collect_profiles(draft, cache, batch, cohort, limit, paths, data_dir, dictionaries)
        if not cohort:
            raise ValueError("No patients meet the cohort criteria")
        finalize(draft, cohort, seed)
        report = verify_benchmark(draft, build_info={"pilot_n": pilot_n, "max_patients": max_patients, "seed": seed,
                                                    "candidates_examined": examined, "mapped_ccsr_codes": len(ccsr)})
        if out_dir.exists() and any(out_dir.iterdir()):
            previous = Path(mkdtemp(prefix=f"{out_dir.name}.previous-", dir=out_dir.parent))
            out_dir.replace(previous)
            print(f"Previous output: {previous}", flush=True)
        draft.replace(out_dir)
    print(report)


def collect_profiles(draft, cache, candidates, cohort, limit, paths, root, dictionaries):
    examined = 0
    with patient_reader(cache) as read_patient:
        for sid in candidates:
            if limit is not None and len(cohort) >= limit:
                break
            result = patient_profile(sid, read_patient(sid), paths, root, dictionaries)
            examined += 1
            if result is None:
                continue
            patient, truth, cohort[sid] = result
            write_json(draft / "inputs" / f"p_{sid}.json", patient)
            write_json(draft / "ground_truth" / f"p_{sid}_gt.json", truth)
    return examined


def case_features(patient, truth):
    features = set()
    for gt in truth["visits"]:
        masks = gt["task_mask"]
        for label, mask in T1_MASKS.items():
            if masks[mask] and gt["task1"][label]:
                features.add(("T1", label))
        if masks["t2"] and gt["task2"]["all_categories"]:
            features.add(("T2", "diagnosis"))
        if masks["t3"]:
            features.update(("T3", action) for action in gt["task3"]["medication_actions"].values())
            if any(row["ingredient_switch"] for row in gt["task3"]["evidence"].values()):
                features.add(("T3", "ingredient_switch"))
        if masks["t4"]:
            features.update((q["modality"], q["label"]) for q in gt["task4"] if q["scored"])
    media = sum(len(v["current_input"]["cxr"]) + len(v["current_input"]["ecg"]) for v in patient["visits"])
    return features, media, len(patient["visits"])


def write_case_examples(draft, scores):
    examples = draft / "case_examples"
    examples.mkdir(exist_ok=True)
    index = [
        "# Longitudinal case examples", "",
        "Each case lists observations at `t_cut`, task masks and outcomes in admission order.", "",
        "[Label definitions and counts](../build_audit_report.md)", "",
        "| Patient | Admissions | CXR and ECG studies available by cutoff | Split |",
        "|---|---:|---:|---|",
    ]
    compact = {sid: score for sid, score in scores.items() if 3 <= score[2] <= 8}
    scores = dict(compact if len(compact) >= 5 else scores)
    covered = set()
    for _ in range(min(5, len(scores))):
        sid = max(scores, key=lambda key: (len(scores[key][0] - covered), len(scores[key][0]), scores[key][1], -scores[key][2], -key))
        features, media, n = scores.pop(sid)
        covered.update(features)
        patient = read_json(draft / "inputs" / f"p_{sid}.json")
        truth = read_json(draft / "ground_truth" / f"p_{sid}_gt.json")
        name = f"patient_{sid}.md"
        index.append(f"| [{sid}]({name}) | {n} | {media} | {truth['split']} |")
        (examples / name).write_text(render_case(patient, truth), encoding="utf-8")
    (examples / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")


def ecg_measurements(intervals):
    measures = []
    if intervals["hr_bpm"] is not None:
        measures.append(f"HR {intervals['hr_bpm']:.1f} bpm")
    if intervals["qtc_bazett_ms"] is not None:
        measures.append(f"QTc {intervals['qtc_bazett_ms']:.1f} ms")
    return ", ".join(measures) or "Measurements unavailable"


def qa_evidence(question):
    evidence = question["objective_evidence"]
    if question["modality"] == "CXR":
        return " ".join(evidence["matched_statements"])
    if question["modality"] == "Lab":
        return (f"Previous discharge {evidence['prior_discharge']['value']:g}, "
                f"first current result {evidence['current']['value']:g}, "
                f"historical discharge mean {evidence['historical_mean']:g} {evidence['current']['unit']}")
    if question["label"] == "Artifact_Alert":
        return " ".join(evidence["artifact_statements"])
    return (f"Historical mean {ecg_measurements(evidence['historical_mean'])}. "
            f"Current ECG {ecg_measurements(evidence['current'])}.")


def render_case(patient, truth):
    subject = patient["patient_meta"]
    visits = list(zip(patient["visits"], truth["visits"]))
    lines = [
        f"# Longitudinal record for patient {subject['subject_id']}", "",
        f"Sex {subject['gender']} · Anchor age {subject['anchor_age']} · Split `{subject['split']}`", "",
        "Counts include observations available by `t_cut`.", "",
        "| Visit | Admission | Decision cutoff | Discharge | Lab results | CXR | ECG | Scored tasks |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for visit, gt in visits:
        meta, current = visit["visit_meta"], visit["current_input"]
        masks = gt["task_mask"]
        tasks = ["T1"] if any(masks[key] for key in T1_MASKS.values()) else []
        tasks.extend(key.upper() for key in ("t2", "t3", "t4") if masks[key])
        lines.append(
            f"| {meta['visit_idx']} | {meta['admittime'][:19]} | {meta['t_cut'][:19]} | "
            f"{visit['completed_visit_summary']['available_after'][:19]} | {current['lab_observation']['n']} | "
            f"{len(current['cxr'])} | {len(current['ecg'])} | {', '.join(tasks) or 'History only'} |"
        )
    for visit, gt in visits:
        meta, current, summary = visit["visit_meta"], visit["current_input"], visit["completed_visit_summary"]
        masks = gt["task_mask"]
        window_start = observation_window(date(meta["admittime"]))
        lines += [
            "", f"## Visit {meta['visit_idx']} · Admission `{meta['hadm_id']}`", "",
            f"{meta['admission_type']} · {meta['admission_location']}", "",
            f"### Observations available by `{meta['t_cut'][:19]}`", "",
            f"First available result per core test since `{window_start}`.", "",
        ]
        if current["labs"]:
            lines += ["| Test | Result | Specimen time | Available at |", "|---|---|---|---|"]
            for lab in current["labs"]:
                lines.append(f"| {lab['name']} | {lab['value']:g} {lab['unit']} | {lab['charttime'][:19]} | {lab['available_at'][:19]} |")
        else:
            lines.append("No core laboratory result was available in this window.")
        lines.append("")
        for study in current["cxr"]:
            images = ", ".join(f"`{path}`" for path in study["image_paths"])
            views = ", ".join(view for view in study["view_position"] if view) or "View unknown"
            lines.append(f"- CXR {study['charttime'][:19]} · {views} · {images}")
        for ecg in current["ecg"]:
            lines.append(f"- ECG {ecg['ecg_time'][:19]} · {ecg_measurements(ecg['intervals'])} · `{ecg['waveform_path']}`")
        if current["prior_tail_meds"]:
            lines += ["", "Active orders near the previous discharge (`prior_tail_meds`)", ""]
            for med in current["prior_tail_meds"]:
                dose = f"{med['dose']:g} {med['dose_unit'] or ''}".strip() if med["dose"] is not None else "Dose unknown"
                lines.append(f"- {med['drug_class']} · {med['ingredient']} · {dose} · {med['route']}")
        lines += [
            "", "### Task 1 · Acute events and readmission", "",
            f"ICU stays during this admission · {len(summary['icu'])}", "",
            "| Outcome | Recorded value | Scored |", "|---|---:|---|",
        ]
        for label, mask in T1_MASKS.items():
            lines.append(f"| `{label}` | {int(gt['task1'][label])} | {'Yes' if masks[mask] else 'No'} |")
        diagnoses = gt["task2"]["all_categories"]
        changes = gt["task2"]["transition_acute_categories"]
        lines += [
            "", f"### Task 2 · Multi-label diagnosis at the cutoff ({'scored' if masks['t2'] else 'masked'})", "",
            "- Admission diagnosis categories · " + (", ".join(diagnoses) or "No mapped diagnoses"),
            "- Optional new or acute subset · " + (
                (", ".join(changes) or "None") if masks.get("t2_transition", masks["t2"]) else "Masked"
            ), "",
            f"### Task 3 · Medication changes ({'scored' if masks['t3'] else 'masked'})", "",
        ]
        if gt["task3"]["medication_actions"]:
            lines += ["| Drug class | Action | Previous → current ingredient | Daily dose change |", "|---|---|---|---|"]
            for drug, action in gt["task3"]["medication_actions"].items():
                ev = gt["task3"]["evidence"][drug]
                before, after = (", ".join(sorted({med["ingredient"] for med in ev[key]})) or "—" for key in ("prior", "current"))
                deltas = ", ".join(f"{dose['ingredient']} {dose['relative_change']:+.0%}" for dose in ev["comparable_doses"]) or "—"
                switch = " (ingredient switch)" if ev["ingredient_switch"] else ""
                lines.append(f"| {drug} | `{action}` | {before} → {after}{switch} | {deltas} |")
        else:
            lines.append("No medication action was assigned for this visit.")
        lines += ["", f"### Task 4 · Current status compared with history ({'scored' if masks['t4'] else 'masked'})", ""]
        if not gt["task4"]:
            lines.append("No question met the comparison and evidence criteria.")
        for question in gt["task4"]:
            role = "scored" if question["scored"] else "auxiliary"
            lines += [
                f"**{question['modality']}** · {question['question']}", "",
                f"`{question['label']}` ({role}) · {qa_evidence(question)}", "",
            ]
        trajectories = summary["lab_trajectories"]
        if trajectories:
            lines += ["", "### Laboratory course through discharge", "",
                      "| Test | First | Minimum | Maximum | Last | Unit |", "|---|---:|---:|---:|---:|---|"]
            for key, series in trajectories.items():
                values = " | ".join(f"{series[tag]['value']:g}" for tag in ("first", "min", "max", "last"))
                lines.append(f"| {key} | {values} | {series['last']['unit']} |")
    outside = patient["outpatient_records"]
    lines += ["", "## Studies outside admission windows", "", f"CXR studies · {len(outside['cxr'])} · ECG studies · {len(outside['ecg'])}", ""]
    outpatient = [(row["charttime"], "CXR", row["study_id"], ", ".join(view for view in row["view_position"] if view))
                  for row in outside["cxr"]]
    outpatient.extend((row["ecg_time"], "ECG", row["study_id"], ecg_measurements(row["intervals"])) for row in outside["ecg"])
    if outpatient:
        lines += ["| Study time | Modality | Study ID | Views or measurements |", "|---|---|---|---|"]
        lines.extend(f"| {at[:19]} | {kind} | `{study_id}` | {detail} |" for at, kind, study_id, detail in sorted(outpatient))
    lines += ["", f"[Full timeline](../inputs/p_{subject['subject_id']}.json) · "
              f"[Labels and evidence](../ground_truth/p_{subject['subject_id']}_gt.json)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pilot_n", type=int, help="Build a pilot of this many eligible patients, prioritizing modality coverage.")
    parser.add_argument("--max_patients", type=int, help="Cap the number of eligible patients. Omit both limits for a full build.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work_dir", type=Path, help="Scratch directory for the filtered source tables (default: system temporary directory).")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.pilot_n, args.max_patients)):
        parser.error("patient limits must be positive")
    source, output = args.data_dir.resolve(), args.out_dir.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        parser.error("the source dataset and output must have separate directory trees")
    work_dir = args.work_dir.resolve() if args.work_dir else None
    if work_dir and work_dir.is_relative_to(source):
        parser.error("the work directory must be outside the source dataset")
    build(source, output, args.pilot_n, args.max_patients, args.seed, work_dir)


if __name__ == "__main__":
    main()
