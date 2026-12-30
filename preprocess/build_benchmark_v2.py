"""Build the two tasks in benchmark_v2.md from the time-indexed MIMIC cohort."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from .benchmark_rules import DRUGS, timestamp
from .build_mimic_bench import DEFAULT_DATA, DEFAULT_OUT, build, read_json, write_json
from .build_qa_v2 import Sources, auxiliary_labels, raw_sources
from .qa_v2 import TEMPLATES, decision_windows
from .tasks_v2 import ACTIONS, COURSES, DIRECTIONS, DOSES, PHENOTYPES, lab_id, medication_target, phenotype, qa_proofs
from .tools_v2 import SCHEMA, project
from .verify_v2 import verify


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                      default=lambda dt: dt.isoformat(sep=" ", timespec="microseconds"))


def register_patient(db, patient, sources):
    sid = patient["patient_meta"]["subject_id"]
    covered, summaries, choices = {}, {}, {}
    for visit in patient["visits"]:
        meta, summary = visit["visit_meta"], visit["completed_visit_summary"]
        hid = meta["hadm_id"]
        summaries[hid] = summary
        covered[hid] = hid in sources.prescribed
        creatinine = summary["lab_trajectories"].get("Creatinine")
        duplicates = []
        if creatinine:
            peak = creatinine["max"]
            duplicates = [r for r in sources.labs[hid, "Creatinine"]
                          if r["available_at"] <= timestamp(summary["available_after"])
                          and r.get("unit") == peak["unit"] and r.get("value") == peak["value"]
                          and r["event_id"] != peak["event_id"]]
            choices[hid] = [lab_id(r) for r in [peak, *duplicates]]
        block = project(hid, summary, meta=meta, covered=covered[hid], duplicate_peaks=duplicates)
        db.execute("INSERT INTO records VALUES (?, ?, 'past', ?)", (sid, hid, encode(block)))
    return covered, summaries, choices


def patient_cases(db, patient, sources, skipped, stats):
    covered, summaries, choices = register_patient(db, patient, sources)
    stats["source"].update("covered" if v else "missing" for v in covered.values())
    sid = patient["patient_meta"]["subject_id"]
    split = patient["patient_meta"]["split"]
    for visit, view, qa in decision_windows(patient, sources, skipped):
        meta = visit["visit_meta"]
        hid, idx = meta["hadm_id"], meta["visit_idx"]
        history = [v["visit_meta"]["hadm_id"] for v in view["history"]]
        db.execute("INSERT INTO windows VALUES (?, ?, ?)", (sid, hid, encode(history)))
        initial = project(hid, view["current_input"])
        db.execute("INSERT INTO records VALUES (?, ?, 'current', ?)", (sid, hid, encode(initial)))
        stats["windows"][split] += 1

        def case(task, kind, question, target, **schema):
            identifiers = {"case_id": f"{hid}:{task}:{kind}", "task": task, "kind": kind,
                           "subject_id": sid, "hadm_id": hid, "visit_idx": idx, "split": split}
            public = {**identifiers, "question": question, "current_input": initial["rows"], **schema}
            private = {**identifiers, "t_cut": meta["t_cut"], **target}
            return public, private

        for name, condition in PHENOTYPES.items():
            target = phenotype(view, name)
            stats["phenotypes"][target["status"]] += 1
            if target["status"] != "scored":
                db.execute("INSERT INTO exclusions VALUES (?, ?, ?, ?, ?)", (sid, hid, "task1", name, target["status"]))
                continue
            stats["courses"][target["answer"]["course"]] += 1
            stats["history"]["changed"] += target["recent_course"] != target["answer"]["course"]
            stats["history"]["potassium_flip"] += target["direction_masked"]
            question = (f"Determine the longitudinal course and recent direction for '{condition}'. "
                        "Use the first measurement from each released prior admission in chronological order and the "
                        "first pre-cutoff measurement from the current admission. Compare the distance beyond the "
                        "reference limit between the previous and current admissions, and cite the key lab records.")
            yield case("task1", name, question, {**target, "subtype": "phenotype", "modality": "structured"},
                       subtype="phenotype", courses=COURSES, directions=[*DIRECTIONS, None])

        target = medication_target(view, visit, covered)
        stats["medication_windows"][target["status"]] += 1
        if target["status"] == "scored":
            for item in target["answer"]["medications"].values():
                stats["actions"][item["action"] or "masked"] += 1
                stats["doses"][item["dose_direction"] or "not_comparable"] += 1
            stats["history"]["complex_classes"] += len(target["complex_classes"])
            question = ("Predict the medication regimen changes for the current admission's final 48 hours before "
                        "discharge relative to the previous admission's final 48 hours before discharge. For each of "
                        "the eight medication classes, submit the predicted action, comparable daily dose direction "
                        "(up or down for >=50% change, otherwise within_band, or null if not comparable), and "
                        "pre-cutoff supporting evidence.")
            yield case("task2", "medications", question, target, drug_classes=list(DRUGS),
                       actions=ACTIONS, dose_directions=[*DOSES, None])
        else:
            db.execute("INSERT INTO exclusions VALUES (?, ?, ?, ?, ?)", (sid, hid, "task2", "medications", target["status"]))

        for prompt, key in qa:
            target = {"answer": key["answer"], "proofs": qa_proofs(key, summaries, choices), "evidence": key["evidence"],
                      "qa_id": prompt["qa_id"], "subtype": "cross_modal_qa",
                      "modality": "image" if prompt["kind"] == "peak_cxr" else "structured"}
            yield case("task1", prompt["kind"], prompt["question"], target,
                       subtype="cross_modal_qa", qa_id=prompt["qa_id"])


def export(cohort, read, root, output):
    """Publish the prompts, private labels and scoped read-only tool database together."""
    splits = read_json(cohort / "splits.json")
    assignments = sorted((sid, s) for s, ids in splits.items() for sid in ids)
    secondary = auxiliary_labels(root)
    skipped, stats = Counter(), defaultdict(Counter)
    subjects, windows = defaultdict(set), defaultdict(set)
    output.mkdir(mode=0o700, parents=True)
    with (closing(sqlite3.connect(output / "server.sqlite")) as db,
          (output / "questions.jsonl").open("x", encoding="utf-8") as prompts,
          (output / "ground_truth.jsonl").open("x", encoding="utf-8") as keys):
        db.executescript(SCHEMA + "CREATE TABLE exclusions(subject INTEGER, admission INTEGER, task TEXT, kind TEXT, reason TEXT);")
        for sid, split in assignments:
            patient = read_json(cohort / "inputs" / f"p_{sid}.json")
            if (patient["patient_meta"]["subject_id"], patient["patient_meta"]["split"]) != (sid, split):
                raise ValueError("Timeline does not match the split")
            sources = Sources(patient, read(sid), root, secondary)
            for prompt, key in patient_cases(db, patient, sources, skipped, stats):
                groups = [prompt["task"], prompt["kind"]]
                if "subtype" in prompt:
                    groups.append(prompt["subtype"])
                for group in groups:
                    stats[group][split] += 1
                    subjects[group].add(sid)
                    windows[group].add(prompt["hadm_id"])
                prompts.write(encode(prompt) + "\n")
                keys.write(encode(key) + "\n")
            db.commit()
    report = {"patients": len(assignments), "counts": dict(stats),
              "patient_counts": {k: len(v) for k, v in subjects.items()},
              "visit_counts": {k: len(v) for k, v in windows.items()},
              "qa_skipped": {k: {r: n for (name, r), n in skipped.items() if name == k} for k in TEMPLATES}}
    write_json(output / "audit.json", report)
    write_json(output / "splits.json", splits)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark_dir", type=Path, default=DEFAULT_OUT, help="Existing cohort with inputs/ and splits.json")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--work_dir", type=Path)
    parser.add_argument("--from_raw", action="store_true", help="Extract a fresh time-indexed cohort first")
    parser.add_argument("--pilot_n", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("Choose a new output directory")
    if args.pilot_n is not None and (not args.from_raw or args.pilot_n < 1):
        parser.error("--pilot_n needs --from_raw and a positive limit")
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent) as tmp:
        cohort = args.benchmark_dir
        if args.from_raw:
            cohort = Path(tmp) / "cohort"
            build(args.data_dir, cohort, args.pilot_n, None, args.seed, args.work_dir)
        inputs = sorted((cohort / "inputs").glob("p_*.json"))
        draft = Path(tmp) / "v2"
        with raw_sources(inputs, args.data_dir, args.work_dir) as read:
            report = export(cohort, read, args.data_dir, draft)
        write_json(draft / "verification.json", verify(draft, args.data_dir))
        draft.rename(args.out_dir)
    print(json.dumps({t: report["counts"].get(t, {}) for t in ("task1", "phenotype", "cross_modal_qa", "task2")}))


if __name__ == "__main__":
    main()
