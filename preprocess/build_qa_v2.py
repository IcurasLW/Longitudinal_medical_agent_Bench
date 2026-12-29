"""Audit or export the six evidence-backed QA types for an existing benchmark cohort."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .benchmark_rules import tail_meds, timestamp
from .benchmark_sources import LAB_ITEMS, SOURCE_COLUMNS, patient_reader, rows, source_paths, stage_sources
from .build_mimic_bench import (
    DEFAULT_DATA, DEFAULT_OUT, attach_to_visits, grouped, lab_records, read_json, write_json,
)
from .qa_v2 import TEMPLATES, order_key, questions


def auxiliary_labels(root):
    """Look for contradictory effusion labels in the other local CXR annotations."""
    labels = defaultdict(set)
    for pattern in ("*negbio.csv*", "*test-set-labeled.csv*"):
        for path in (root / "CXR").glob(pattern):
            for row in rows(path):
                value = row["Pleural Effusion"]
                if value:
                    labels[row["study_id"]].add(float(value))
    return labels


class Sources:
    """Match snapshot evidence to the original lab rows, prescriptions and masked CXR labels."""

    def __init__(self, patient, raw, root, secondary):
        self.root = root
        self.secondary = secondary
        self.labs = defaultdict(list)
        self.beta = {}
        self.cxr = {}
        admissions = []
        prescriptions, pharmacy = grouped(raw["prescriptions"]), grouped(raw["pharmacy"])
        self.prescribed = set(prescriptions)
        for visit in patient["visits"]:
            meta, summary = visit["visit_meta"], visit["completed_visit_summary"]
            hid = meta["hadm_id"]
            start, end = timestamp(meta["admittime"]), timestamp(summary["available_after"])
            admissions.append({"hadm_id": hid, "admittime": start, "dischtime": end})
            if hid in self.prescribed:
                details = {r["pharmacy_id"]: r for r in pharmacy[hid]}
                meds = tail_meds(prescriptions[hid], details, hid, start, end)
                self.beta[hid] = [order_key(r) for r in meds if r["drug_class"] == "Beta_Blockers"]
            for study in summary["cxr"]:
                self.cxr[study["study_id"]] = study

        labs = lab_records(r for r in raw["labevents"] if int(r["itemid"]) in LAB_ITEMS)
        inpatient, _ = attach_to_visits(labs, admissions, "charttime")
        for hid, records in inpatient.items():
            for row in records:
                name = LAB_ITEMS[row["itemid"]][0]
                self.labs[hid, name].append(row)

    def effusion(self, study):
        sid = study["study_id"]
        full = self.cxr[sid]
        if not study["image_paths"] or full["image_paths"] != study["image_paths"]:
            return None
        label = full["chexpert"].get("Pleural Effusion")
        if label not in (0, 1) or self.secondary.get(str(sid), set()) - {label}:
            return None
        for path in study["image_paths"]:
            try:
                with Image.open(self.root / path) as image:
                    image.load()
            except OSError:
                return None
        return label


def export(inputs, read, root, output=None):
    secondary = auxiliary_labels(root)
    accepted, skipped, visits = Counter(), Counter(), Counter()
    covered = set()
    with ExitStack() as files:
        if output:
            output.mkdir(parents=True, mode=0o700)
            prompts, keys = [files.enter_context((output / f"{name}.jsonl").open("x", encoding="utf-8"))
                             for name in ("questions", "ground_truth")]
        for path in inputs:
            patient = read_json(path)
            sid, split = patient["patient_meta"]["subject_id"], patient["patient_meta"]["split"]
            sources = Sources(patient, read(sid), root, secondary)
            visits[split] += sum(v["visit_meta"]["eval_eligible"] for v in patient["visits"][1:])
            for prompt, key in questions(patient, sources, skipped):
                accepted[prompt["kind"], split] += 1
                covered.add((sid, prompt["visit_idx"]))
                if output:
                    for stream, record in ((prompts, prompt), (keys, key)):
                        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    report = {"eligible_visits": sum(visits.values()), "covered_visits": len(covered),
              "questions": sum(accepted.values()), "types": {}}
    for kind in TEMPLATES:
        counts = {s: accepted[kind, s] for s in ("train", "val", "test")}
        reasons = {reason: n for (k, reason), n in skipped.items() if k == kind}
        report["types"][kind] = {"accepted": counts, "skipped": reasons}
    if output:
        write_json(output / "audit.json", report)
    return report


@contextmanager
def raw_sources(inputs, root, work_dir):
    if not inputs:
        raise FileNotFoundError("No benchmark patient files found")
    ids = [int(p.stem[2:]) for p in inputs]
    paths = source_paths(root)
    tables = {"labevents", "prescriptions", "pharmacy"}
    with TemporaryDirectory(dir=work_dir) as temp:
        stage_sources({k: paths[k] if k in tables else None for k in SOURCE_COLUMNS}, ids, Path(temp))
        with patient_reader(Path(temp)) as read:
            yield read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark_dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out_dir", type=Path, help="New directory for prompts, keys and audit. Omit for counts only.")
    parser.add_argument("--work_dir", type=Path, help="Parent directory for temporary filtered source tables.")
    args = parser.parse_args()
    inputs = sorted((args.benchmark_dir / "inputs").glob("p_*.json"))
    with raw_sources(inputs, args.data_dir, args.work_dir) as read:
        report = export(inputs, read, args.data_dir, args.out_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
