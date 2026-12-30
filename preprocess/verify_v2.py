"""Replay the generated answer keys against the agent's scoped tools and scoring code."""

import argparse
from collections import Counter
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path

from evaluation.evaluate_v2 import cases, score_case
from .benchmark_rules import timestamp
from .tasks_v2 import PHENOTYPES
from .tools_v2 import ToolSession, connect


def reference(key):
    """A scoring fixture derived from this exact case's key. Never used as an agent prediction."""
    task, kind = key["task"], key["kind"]
    calls = [{"tool": "list_visits"}]

    def query(source, **filters):
        calls.append({"tool": "query_records", "args": {"source": source, "filters": filters}})

    answer = deepcopy(key["answer"])
    result = {"case_id": key["case_id"], "mode": "full", "answer": answer, "calls": calls}
    if task == "task2":
        query("medications")
        return result
    proof = key["proofs"][0]
    result["evidence"] = [group[0] for group in proof["groups"]]
    if kind in PHENOTYPES:
        query("labs", name=kind, position="first")
    elif kind in ("peak_qtc", "peak_cxr"):
        query("labs", name="Creatinine", position="max")
        query("ecg" if kind == "peak_qtc" else "cxr")
    elif kind == "icu_cxr":
        query("icu")
        query("cxr")
    elif kind == "nearest":
        query("labs", name="Potassium", position="last")
        query("ecg")
    elif kind == "beta_count":
        query("medications")
        query("ecg")
    elif kind == "hemoglobin_claim":
        query("labs", name="Hemoglobin", position="first")
        query("ecg")
        answer.pop("valid_counterexamples")
        if not answer["supported"]:
            answer["counterexample_hadm_id"] = proof["counterexample_hadm_id"]
    for ref in proof.get("open", []):
        modality, sid = ref.split(":")
        calls.append({"tool": "open_study", "args": {"study_id": sid, "modality": modality}})
    return result


def check_window(session, key):
    cutoff = timestamp(key["t_cut"])
    for hid, block in session.blocks.items():
        if hid == session.current:
            until = cutoff
            if any(r["source"] not in ("labs", "ecg", "cxr") for r in block["rows"]):
                raise ValueError("Current input contains discharge information")
        else:
            until = timestamp(block["visit"]["dischtime"])
            if until > cutoff or block["visit"]["visit_idx"] >= key["visit_idx"]:
                raise ValueError("History includes an unreleased admission")
        for row in block["rows"]:
            if row["hadm_id"] != hid or any(k in row for k in ("cxr_report", "chexpert", "report_0", "image_paths")):
                raise ValueError("Invalid event source or exposed report")
            for field in ("charttime", "available_at", "ecg_time", "starttime", "intime", "outtime"):
                if row.get(field) and timestamp(row[field]) > until:
                    raise ValueError("Observation past the release boundary")


def verify(directory, root):
    counts, seen, windows = Counter(), set(), set()
    splits = json.loads((directory / "splits.json").read_text())
    owners = {sid: s for s, ids in splits.items() for sid in ids}
    if set(splits) != {"train", "val", "test"} or len(owners) != sum(map(len, splits.values())):
        raise ValueError("Expected three disjoint patient splits")
    with closing(connect(directory)) as db:
        for prompt, key in cases(directory):
            case_id = key["case_id"]
            if case_id in seen or owners[key["subject_id"]] != key["split"]:
                raise ValueError("Duplicate case or split mismatch")
            seen.add(case_id)
            if set(prompt) & {"answer", "evidence", "prior_tail_meds", "qa_questions", "t_cut", "proofs"}:
                raise ValueError("Private fields exposed to the agent")
            session = ToolSession(db, prompt, root)
            if prompt["current_input"] != session.initial["current_input"]:
                raise ValueError("Initial observation differs from the tool view")
            if key["hadm_id"] not in windows:
                check_window(session, key)
                windows.add(key["hadm_id"])
            row = score_case(key, reference(key), session)
            if row["joint"] != 1:
                raise ValueError(f"Could not reproduce the {key['kind']} answer and evidence")
            for proof in key.get("proofs", []):
                if any(not set(group) <= session.visible for group in proof["groups"]):
                    raise ValueError("Alternative citation missing from retrieved records")
            counts[key["task"]] += 1
    audit = json.loads((directory / "audit.json").read_text())
    if any(counts[t] != sum(audit["counts"].get(t, {}).values()) for t in ("task1", "task2")):
        raise ValueError("Audit totals differ from exported records")
    return {"verified_cases": len(seen), "by_task": dict(counts), "verified_windows": len(windows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark_dir", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("/home/a1866823/Project/Dataset/MIMIC-IV"))
    args = parser.parse_args()
    print(json.dumps(verify(args.benchmark_dir, args.data_dir)))


if __name__ == "__main__":
    main()
