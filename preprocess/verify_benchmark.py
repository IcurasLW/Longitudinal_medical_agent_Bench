#!/usr/bin/env python3
"""Audit a longitudinal benchmark and optionally export model-visible visit snapshots."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from .benchmark_rules import (
    ACTION_CLASSES, DRUGS, DX_PREFIXES, PRESSOR_WORDS, QA_CLASSES, T1_MASKS, decision_time,
    observation_window, snapshot, timestamp,
)


SPLITS = ("train", "val", "test")
DEPTHS = ("2", "3", ">=4")
INPUT_FIELDS = {"chief_clue", "prior_tail_meds", "labs", "lab_observation", "cxr", "ecg"}
CXR_FIELDS = {"study_id", "charttime", "view_position", "image_paths"}
ECG_FIELDS = {"study_id", "ecg_time", "waveform_path", "intervals", *(f"report_{i}" for i in range(18))}
LAB_FIELDS = {"name", "value", "unit", "ref_low", "ref_high", "itemid", "event_id", "source_hadm_id",
              "charttime", "storetime", "available_at"}
WITNESS_FIELDS = LAB_FIELDS - {"name", "value", "unit", "ref_low", "ref_high"}


def depth_group(visit_idx):
    return str(visit_idx) if visit_idx < 4 else ">=4"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def audit_lab(row, start, horizon, hadm):
    chart, stored, available = (timestamp(row[field]) for field in ("charttime", "storetime", "available_at"))
    require(start <= chart <= available <= horizon and available == max(chart, stored or chart),
            "Lab specimen time or result availability violates its observation window")
    require(row["source_hadm_id"] in (None, hadm), "A lab was assigned to the wrong admission")


def audit_media(records, field, start, horizon):
    times = [timestamp(row[field]) for row in records]
    require(times == sorted(times) and all(start <= stamp <= horizon for stamp in times),
            "Media is out of order or violates its observation window")


def audit_visit(patient, index, truth, manifest):
    visit = patient["visits"][index]
    meta, current, summary = visit["visit_meta"], visit["current_input"], visit["completed_visit_summary"]
    mask, evidence = truth["task_mask"], truth["task1_evidence"]
    admit, cutoff, discharge = (timestamp(value) for value in (meta["admittime"], meta["t_cut"], summary["available_after"]))
    hid = meta["hadm_id"]
    start = observation_window(admit)
    require(meta["visit_idx"] == truth["visit_idx"] == index + 1 and hid == truth["hadm_id"] and meta["t_cut"] == truth["t_cut"],
            "Input and truth visit keys differ")
    require(meta["is_index_visit"] == (index == 0), "Incorrect index visit marker")
    require(cutoff == decision_time(admit, [timestamp(at) for at in evidence["icu_times"]],
                                    [{"starttime": timestamp(row["starttime"])} for row in evidence["interventions"] + evidence["airway_status"]]),
            "Decision cutoff disagrees with its recorded anchors")
    require(set(current) == INPUT_FIELDS and current["chief_clue"] is None and not PRESSOR_WORDS.search(json.dumps(current)),
            "Current input has prohibited text or fields")
    prior = patient["visits"][index - 1]["completed_visit_summary"] if index else None
    prior_meds = prior["tail_meds"] if prior and timestamp(prior["available_after"]) <= cutoff else []
    require(current["prior_tail_meds"] == prior_meds and all(med["hadm_id"] != hid and timestamp(med["starttime"]) <= cutoff
                                                            for med in prior_meds), "Current input exposes medication outside its released prior visit")
    require(all(set(row) == CXR_FIELDS and len(row["image_paths"]) == len(row["view_position"])
                for row in current["cxr"]), "Current CXR contains non-image fields or misaligned views")
    require(all(set(row) == ECG_FIELDS for row in current["ecg"]), "Current ECG contains unexpected fields")
    audit_media(current["cxr"], "charttime", start, min(cutoff, discharge))
    audit_media(current["ecg"], "ecg_time", start, min(cutoff, discharge))
    require(len({row["name"] for row in current["labs"]}) == len(current["labs"]), "More than one current result for a lab entity")
    for row in current["labs"]:
        require(set(row) == LAB_FIELDS, "Unexpected data in current labs")
        audit_lab(row, start, cutoff, hid)
    lab = current["lab_observation"]
    require(set(lab) == {"n", "storetime_fallback_n", "witness"} and len(current["labs"]) <= lab["n"]
            and 0 <= lab["storetime_fallback_n"] <= lab["n"] and bool(lab["witness"]) == bool(lab["n"]),
            "Lab availability counts are inconsistent")
    if lab["witness"]:
        require(set(lab["witness"]) == WITNESS_FIELDS, "Unexpected data in lab coverage witness")
        audit_lab(lab["witness"], start, cutoff, hid)
    eligible = lab["n"] > 0 and cutoff < discharge
    require(eligible == meta["eval_eligible"] and (eligible and index > 0 or not any(mask.values())),
            "Visit eligibility and task masks disagree")
    require(not evidence["elective_direct_icu"] or (not mask["t1_icu"] and not mask["t1_intervention"]),
            "Elective direct ICU admission is missing its masks")
    followup = evidence["readmission"]
    next_admit = timestamp(followup["next_admittime"])
    observed = bool(next_admit and next_admit > discharge) or timestamp(followup["last_observed_at"]) >= discharge + timedelta(days=30)
    readmitted = bool(followup["survived"] and next_admit and timedelta() < next_admit - discharge <= timedelta(days=30))
    require(observed == followup["followup_observable"] and readmitted == truth["task1"]["readmission_30d"]
            and (not mask["t1_readmission"] or observed and followup["survived"]), "Invalid 30-day readmission truth or follow-up mask")
    require(truth["task1"]["icu_escalation"] == any(timestamp(at) > cutoff for at in evidence["icu_times"])
            and truth["task1"]["critical_intervention"] == any(timestamp(ev["starttime"]) > cutoff for ev in evidence["interventions"])
            and truth["task1"]["organ_decompensation"] == bool(evidence["organ_triggers"])
            and (not mask["t1_organ"] or evidence["organ_observed"]), "Task 1 truth disagrees with its recorded evidence")
    require(all(isinstance(truth["task1"][key], bool) and isinstance(mask[mask_key], bool) for key, mask_key in T1_MASKS.items()),
            "Task 1 labels and masks must be booleans")
    require(set(truth["task2"]["transition_acute_categories"]) <= set(truth["task2"]["all_categories"]) <= DX_PREFIXES.keys(),
            "Diagnosis labels are outside their taxonomy")
    if "t2_transition" in mask:
        diagnosis_scored = eligible and index > 0 and bool(summary["diagnoses"])
        has_baseline = bool(prior and prior["diagnoses"] and timestamp(prior["available_after"]) <= cutoff)
        require(mask["t2"] == diagnosis_scored and mask["t2_transition"] == (diagnosis_scored and has_baseline),
                "Task 2 masks disagree with current and prior diagnosis availability")
    require(set(truth["task3"]["medication_actions"].values()) <= set(ACTION_CLASSES), "Unexpected medication action")

    audit_media(summary["cxr"], "charttime", start, discharge)
    audit_media(summary["ecg"], "ecg_time", start, discharge)
    for trajectory in summary["lab_trajectories"].values():
        for key in ("first", "min", "max", "last"):
            audit_lab(trajectory[key], start, discharge, hid)
    require(all(med["hadm_id"] == hid and timestamp(med["starttime"]) <= discharge for med in summary["tail_meds"]),
            "Discharge summary medication does not belong to its visit")
    for stay in summary["icu"]:
        require(timestamp(stay["intime"]) <= timestamp(stay["outtime"]) <= discharge, "ICU summary has invalid stay times")
        require(all(timestamp(event["starttime"]) <= discharge for event in stay["critical_interventions"]),
                "An ICU intervention postdates summary release")
        require(all(max(timestamp(vital["charttime"]), timestamp(vital["storetime"]) or timestamp(vital["charttime"])) <= discharge
                    for extrema in stay["vital_extrema"].values() for vital in extrema.values()),
                "An ICU vital postdates summary release")
    view = snapshot(patient, index + 1)
    require(set(view["visit_meta"]) == {"visit_idx", "hadm_id", "is_index_visit"}, "Model input exposes current decision anchors")
    require(all(past["visit_meta"]["visit_idx"] < index + 1 and timestamp(past["completed_visit_summary"]["available_after"]) <= cutoff
                for past in view["history"]), "A future or unfinished visit is visible in the model snapshot")
    for kind, field in (("cxr", "charttime"), ("ecg", "ecg_time")):
        require(all(timestamp(record[field]) <= cutoff for record in view["outpatient_records"][kind]),
                "A future outpatient study is visible in the model snapshot")
    past_cxrs = view["outpatient_records"]["cxr"] + [study for past in view["history"]
                                                     for study in past["completed_visit_summary"]["cxr"]]
    require(all(set(study) == CXR_FIELDS or (study.get("report_available_at") and timestamp(study["report_available_at"]) <= cutoff)
                for study in past_cxrs), "A report without a known release time is visible in the model snapshot")
    questions = {q["qa_id"]: q for q in view["qa_questions"]}
    require(len({q["qa_id"] for q in truth["task4"]}) == len(truth["task4"])
            and all(q["qa_id"] in questions and q["modality"] == questions[q["qa_id"]]["modality"]
                    and q["target_entity"] == questions[q["qa_id"]]["target_entity"]
                    and q["label"] in (*QA_CLASSES, "Artifact_Alert") and q["scored"] == (q["label"] in QA_CLASSES)
                    for q in truth["task4"]), "QA truth cannot be matched to label-independent model questions")
    require(mask["t4"] == (eligible and index > 0 and any(q["scored"] for q in truth["task4"])), "Task 4 mask differs from scored QA labels")
    require(manifest is not None and manifest["visit_idx"] == index + 1 and manifest["split"] == patient["patient_meta"]["split"]
            and manifest["admittime"] == admit and manifest["t_cut"] == cutoff and manifest["task_mask"] == mask
            and manifest["is_index_visit"] == meta["is_index_visit"] and manifest["eval_eligible"] == eligible
            and manifest["labs_n"] == lab["n"] and manifest["lab_storetime_fallback_n"] == lab["storetime_fallback_n"]
            and manifest["core_labs_n"] == len(current["labs"]) and manifest["cxr_n"] == len(current["cxr"])
            and manifest["ecg_n"] == len(current["ecg"]) and manifest["icu_stays_n"] == len(summary["icu"]),
            "Visit manifest and JSON records disagree")
    return view


def update_stats(stats, visit, truth):
    meta = visit["visit_meta"]
    idx = meta["visit_idx"]
    mask = truth["task_mask"]
    stats["visits"] += 1
    labs = visit["current_input"]["lab_observation"]
    stats["labs"] += labs["n"]
    stats["lab_fallback"] += labs["storetime_fallback_n"]
    stats["cxr_visits"] += bool(visit["current_input"]["cxr"])
    stats["ecg_visits"] += bool(visit["current_input"]["ecg"])
    if idx < 2:
        return
    depth = depth_group(idx)
    stats["depth", depth] += 1
    stats["eligible", depth] += meta["eval_eligible"]
    if meta["eval_eligible"]:
        admit, cutoff = timestamp(meta["admittime"]), timestamp(meta["t_cut"])
        if cutoff < admit:
            stats["pre_admission"] += 1
        elif cutoff < decision_time(admit, [], []):
            stats["early_inpatient"] += 1
        else:
            stats["default_cutoff"] += 1
    for label, mask_key in T1_MASKS.items():
        if mask[mask_key]:
            stats["t1", label, "n"] += 1
            stats["t1", label, "positive"] += truth["task1"][label]
    if mask["t2"]:
        stats["t2"] += 1
        for diagnosis in truth["task2"]["all_categories"]:
            stats["t2", "all_categories", diagnosis] += 1
    if mask.get("t2_transition", mask["t2"]):
        stats["t2_transition"] += 1
        for diagnosis in truth["task2"]["transition_acute_categories"]:
            stats["t2", "transition_acute_categories", diagnosis] += 1
    if mask["t3"]:
        stats["t3"] += 1
        for drug, action in truth["task3"]["medication_actions"].items():
            stats["t3", action] += 1
            stats["t3", drug, action] += 1
            stats["switches"] += truth["task3"]["evidence"][drug]["ingredient_switch"]
    stats["t4"] += mask["t4"]
    for question in truth["task4"]:
        stats["t4", question["modality"], question["label"]] += 1
        stats["qa_scored"] += question["scored"]
    followup = truth["task1_evidence"]["readmission"]
    if meta["eval_eligible"] and followup["survived"] and not followup["followup_observable"]:
        stats["censored_readmissions"] += 1


def ratio(n, d):
    return f"{n / d:.1%}" if d else "—"


def report_text(by_split, strata, build_info):
    stats = {**by_split, "all": sum(by_split.values(), Counter())}
    core = ["| Split | Patients | Visits | Eligible depth ≥ 2 | T1 ICU | T1 intervention | T1 30d readmit | T1 organ | T2 visits | T3 visits | T4 visits | T4 QA |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    binary = ["| Split | Label | Positive | Scored | Positive rate |", "|---|---|---:|---:|---:|"]
    depths = ["| Split | Depth 2 eligible / total | Depth 3 eligible / total | Depth ≥ 4 eligible / total | CXR visits | ECG visits | Lab storetime fallback |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    timing = ["| Split | Before admission | Admission to <5 h 30 min | At 5 h 30 min |",
              "|---|---:|---:|---:|"]
    diagnoses = ["| Split | Scored visits | Positive tags | Mean tags per visit | Comparison visits | New or acute tags | Mean per comparison |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
    medicines = ["| Split | Scored actions | Initiate | Hold_or_Stop | Dose_Adjust | Continue | Ingredient switches |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
    qa = ["| Split | Modality | Scored questions | Acute_Worsening | Chronic_Stable | Improving_Resolving | Artifact_Alert (auxiliary) |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for split, s in stats.items():
        eligible = sum(s["eligible", depth] for depth in DEPTHS)
        counts = " | ".join(str(s["t1", key, "n"]) for key in T1_MASKS)
        core.append(f"| {split} | {s['patients']} | {s['visits']} | {eligible} | {counts} | {s['t2']} | {s['t3']} | {s['t4']} | {s['qa_scored']} |")
        timing.append(f"| {split} | {s['pre_admission']} | {s['early_inpatient']} | {s['default_cutoff']} |")
        for key in T1_MASKS:
            n, pos = s["t1", key, "n"], s["t1", key, "positive"]
            binary.append(f"| {split} | {key} | {pos} | {n} | {ratio(pos, n)} |")
        visit_counts = " | ".join(f"{s['eligible', depth]} / {s['depth', depth]}" for depth in DEPTHS)
        depths.append(f"| {split} | {visit_counts} | {s['cxr_visits']} | {s['ecg_visits']} | "
                      f"{s['lab_fallback']} / {s['labs']} ({ratio(s['lab_fallback'], s['labs'])}) |")
        all_tags = sum(s["t2", "all_categories", name] for name in DX_PREFIXES)
        new_tags = sum(s["t2", "transition_acute_categories", name] for name in DX_PREFIXES)
        mean_tags = f"{all_tags / s['t2']:.2f}" if s["t2"] else "—"
        mean_new = f"{new_tags / s['t2_transition']:.2f}" if s["t2_transition"] else "—"
        diagnoses.append(f"| {split} | {s['t2']} | {all_tags} | {mean_tags} | {s['t2_transition']} | {new_tags} | {mean_new} |")
        total = sum(s["t3", action] for action in ACTION_CLASSES)
        distribution = " | ".join(f"{s['t3', a]} ({ratio(s['t3', a], total)})" for a in ACTION_CLASSES)
        medicines.append(f"| {split} | {total} | {distribution} | {s['switches']} |")
        for modality in ("Lab", "CXR", "ECG"):
            scored = sum(s["t4", modality, label] for label in QA_CLASSES)
            label_counts = " | ".join(str(s["t4", modality, label]) for label in (*QA_CLASSES, "Artifact_Alert"))
            qa.append(f"| {split} | {modality} | {scored} | {label_counts} |")
        totals = [sum(s["t4", modality, label] for modality in ("Lab", "CXR", "ECG"))
                  for label in (*QA_CLASSES, "Artifact_Alert")]
        qa.append(f"| {split} | All modalities | {s['qa_scored']} | " + " | ".join(map(str, totals)) + " |")
    overall = stats["all"]
    diagnosis_counts = ["| Category | All visits with category | Visits with new or acute category |", "|---|---:|---:|"]
    for name in DX_PREFIXES:
        diagnosis_counts.append(f"| {name} | {overall['t2', 'all_categories', name]} | {overall['t2', 'transition_acute_categories', name]} |")
    drug_counts = ["| Drug class | Initiate | Hold_or_Stop | Dose_Adjust | Continue |", "|---|---:|---:|---:|---:|"]
    for drug in DRUGS:
        counts = " | ".join(str(overall["t3", drug, action]) for action in ACTION_CLASSES)
        drug_counts.append(f"| {drug} | {counts} |")
    bins = ["| Disease stratum | Admissions | Train | Val | Test |", "|---|---|---:|---:|---:|"]
    for (disease, bucket), counts in sorted(strata.items()):
        bins.append(f"| {disease} | {bucket} | {counts['train']} | {counts['val']} | {counts['test']} |")
    lines = ["# MIMIC-IV longitudinal build audit", "", "**PASS**", ""]
    if build_info:
        lines += [f"<!-- build-metadata {json.dumps(build_info, sort_keys=True)} -->", "",
                  f"Seed {build_info['seed']} · Pilot limit {build_info['pilot_n']} · Patient limit {build_info['max_patients']} · "
                  f"Candidate records processed {build_info['candidates_examined']} · Local CCSR codes mapped {build_info['mapped_ccsr_codes']}", ""]
    lines += [
        "## Prediction point and labels", "",
        "Scoring starts at visit 2. All tasks share `t_cut` and use per-target scoring masks.", "",
        "| Task | Label space | Target time |",
        "|---|---|---|",
        f"| 1 · Acute events | {len(T1_MASKS)} independent binary outcomes | ICU entry, intervention or organ deterioration after cutoff through discharge. Readmission within 30 days after discharge. |",
        f"| 2 · Multi-label diagnosis | {len(DX_PREFIXES)} possible categories | Predict all categories coded for this admission from evidence available by `t_cut`. |",
        f"| 3 · Medication changes | {len(ACTION_CLASSES)} possible actions for each of {len(DRUGS)} drug classes | Current versus previous near-discharge prescriptions. |",
        f"| 4 · Longitudinal QA | {len(QA_CLASSES)} scored classes per question | Interpret the first available current study or lab result using earlier observations. |",
        "", "## Decision time relative to admission", "",
        "The observation window starts 24 hours before admission and ends 30 minutes before the earliest of ICU entry, "
        "vasopressor use, invasive ventilation or airway documentation, and six hours after admission.", "",
        "The table counts eligible visits from visit 2 onward.", "",
        *timing, "", "## Cohort and task coverage", "",
        "Task 1 columns count scored visits per outcome. T4 QA counts scored questions. A visit can contribute several questions.", "",
        *core, "", "## Visit depth and modalities", "", *depths, "", "## Split strata", "", *bins, "",
        "## Task 1 · Acute events and readmission", "",
        *binary, "",
        f"Same-hospital readmission excludes in-hospital deaths and {overall['censored_readmissions']} "
        "survivor visits with incomplete follow-up.", "",
        "## Task 2 · Multi-label diagnosis at the cutoff", "",
        "`all_categories` counts each ICD category once per admission. "
        "`transition_acute_categories` includes categories absent from the previous admission and explicitly acute codes. "
        "The comparison requires diagnosis records from both admissions.", "",
        *diagnoses, "", *diagnosis_counts, "",
        "## Task 3 · Medication changes", "",
        "Each drug class present near either discharge contributes one action. "
        "Dose comparisons match ingredient, route and unit.", "",
        *medicines, "", *drug_counts, "",
        "## Task 4 · Current status compared with history", "",
        "ECG questions score worsening and stable findings. `Artifact_Alert` marks suspected lead reversal.", "",
        *qa, "",
    ]
    return "\n".join(lines), "Verification PASS\n\n" + "\n".join(core)


def verify_benchmark(out_dir, snapshot_dir=None, snapshot_split="test", build_info=None):
    splits = read_json(out_dir / "splits.json")
    require(set(splits) == set(SPLITS), "Expected train, val and test splits")
    subjects = {sid: split for split, ids in splits.items() for sid in ids}
    require(len(subjects) == sum(map(len, splits.values())), "A subject appears more than once across split lists")
    require({p.name for p in (out_dir / "inputs").glob("p_*.json")} == {f"p_{sid}.json" for sid in subjects}
            and {p.name for p in (out_dir / "ground_truth").glob("p_*_gt.json")} == {f"p_{sid}_gt.json" for sid in subjects},
            "Split membership differs from the input or ground-truth files")
    manifest = {}
    for batch in pq.ParquetFile(out_dir / "manifest.parquet").iter_batches():
        for row in batch.to_pylist():
            key = row["subject_id"], row["hadm_id"]
            require(key not in manifest, "Duplicate subject and admission in manifest")
            manifest[key] = row
    stats = {split: Counter() for split in SPLITS}
    strata = defaultdict(Counter)
    if snapshot_dir:
        require(not any(snapshot_dir.resolve().is_relative_to((out_dir / name).resolve()) for name in ("inputs", "ground_truth")),
                "Export snapshots outside the input and ground-truth archives")
        snapshot_dir.mkdir(parents=True, exist_ok=True)
    for sid, split in subjects.items():
        patient = read_json(out_dir / "inputs" / f"p_{sid}.json")
        truth = read_json(out_dir / "ground_truth" / f"p_{sid}_gt.json")
        require(patient["patient_meta"]["subject_id"] == truth["subject_id"] == sid and
                patient["patient_meta"]["split"] == truth["split"] == split, "Patient identity or split does not match the file")
        visits = patient["visits"]
        require(len(visits) == len(truth["visits"]) and sum(v["visit_meta"]["eval_eligible"] for v in visits) >= 2,
                "Visit counts differ or patient has fewer than two evaluable visits")
        visit_order = [(v["visit_meta"]["admittime"], v["visit_meta"]["hadm_id"]) for v in visits]
        require(visit_order == sorted(visit_order), "Patient visits are not in chronological order")
        stats[split]["patients"] += 1
        for index, (visit, gt) in enumerate(zip(visits, truth["visits"])):
            m = manifest.pop((sid, gt["hadm_id"]), None)
            view = audit_visit(patient, index, gt, m)
            update_stats(stats[split], visit, gt)
            if index == 0:
                strata[m["disease_stratum"], m["admission_count_bucket"]][split] += 1
            if snapshot_dir and (snapshot_split in ("all", split)) and index > 0 and visit["visit_meta"]["eval_eligible"]:
                (snapshot_dir / f"p_{sid}_v_{index + 1}.json").write_text(json.dumps(view, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    require(not manifest, "Manifest contains visits absent from the input archives")
    audit = out_dir / "build_audit_report.md"
    if build_info is None and audit.exists():
        embedded = re.search(r"<!-- build-metadata (.+) -->", audit.read_text(encoding="utf-8"))
        build_info = json.loads(embedded[1]) if embedded else None
    body, core = report_text(stats, strata, build_info)
    audit.write_text(body, encoding="utf-8")
    return core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--snapshot_dir", type=Path, help="Optional output directory for point-in-time patient snapshots.")
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="test", help="Split to export as model snapshots.")
    args = parser.parse_args()
    print(verify_benchmark(args.out_dir, args.snapshot_dir, args.split))


if __name__ == "__main__":
    main()
