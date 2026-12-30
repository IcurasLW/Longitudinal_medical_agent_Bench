"""Score v2 JSONL submissions by replaying tool calls on the corresponding history view."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path

from evaluation.evaluate import LabelCounts, average, quotient
from preprocess.benchmark_rules import DRUGS
from preprocess.qa_v2 import TEMPLATES
from preprocess.tasks_v2 import ACTIONS, COURSES, DIRECTIONS, DOSES, PHENOTYPES
from preprocess.tools_v2 import MODES, ToolSession, connect


def replay(session, calls):
    for call in calls:
        session.call(call["tool"], **call.get("args", {}))


def proof_score(proof, cited, session):
    groups = [set(g) for g in proof["groups"]]
    hits = sum(bool(g & cited & session.visible) for g in groups)
    extras = cited - (set.union(*groups) & session.visible)
    f1 = 2 * hits / (len(groups) + hits + len(extras))
    scope = set(proof.get("scope", [])) <= session.visible
    opened = set(proof.get("open", [])) <= session.opened
    return hits == len(groups) and not extras and scope and opened, f1


def qa_equal(truth, answer):
    actual = truth["answer"]
    kind = truth["kind"]
    if kind == "hemoglobin_claim":
        example = answer.get("counterexample_hadm_id")
        return answer["supported"] is actual["supported"] and (
            example is None if actual["supported"] else example in actual["valid_counterexamples"])
    if kind == "beta_count":
        return (actual["count"] == answer["count"] and
                sorted(actual["lower_hr_hadm_ids"]) == sorted(answer["lower_hr_hadm_ids"]))
    if kind == "icu_cxr":
        return (actual["shorter_hadm_id"] == answer["shorter_hadm_id"] and
                sorted(actual["intervals"], key=lambda r: r["hadm_id"]) ==
                sorted(answer["intervals"], key=lambda r: r["hadm_id"]))
    return actual == answer


def score_case(key, submission, session):
    replay(session, submission.get("calls", []))
    target, answer, task = key["answer"], submission["answer"], key["task"]
    result = {"subject": key["subject_id"], "kind": key["kind"], "calls": len(session.trace)}
    if task == "task2":
        meds = answer["medications"]
        if set(meds) != set(DRUGS):
            raise ValueError("Submit all eight medication classes")
        rows = []
        for drug, value in meds.items():
            action, dose = value["action"], value["dose_direction"]
            if drug in key["masked"]:
                continue
            if action not in ACTIONS or dose not in (*DOSES, None):
                raise ValueError("Unknown medication action or dose direction")
            gold = target["medications"][drug]
            citations = set(value.get("evidence", []))
            rows.append({"drug": drug, "actual": gold["action"], "prediction": action,
                         "dose": gold["dose_direction"], "predicted_dose": dose,
                         "evidence": bool(citations) and citations <= session.visible,
                         "correct": action == gold["action"] and
                         (gold["dose_direction"] is None or dose == gold["dose_direction"])})
        return {**result, "rows": rows, "answer": average(r["correct"] for r in rows),
                "joint": average(r["correct"] and r["evidence"] for r in rows)}

    if key["kind"] in PHENOTYPES:
        if answer["course"] not in COURSES or answer["direction"] not in (*DIRECTIONS, None):
            raise ValueError("Unknown course or direction")
        correct = answer["course"] == target["course"] and (
            key["direction_masked"] or answer["direction"] == target["direction"])
        result.update(subtype="phenotype", modality="structured",
                      actual=target["course"], prediction=answer["course"], direction=target["direction"],
                      predicted_direction=answer["direction"], last_negative=key["last_negative"],
                      history_changes_answer=target["course"] != key["recent_course"])
    else:
        correct = qa_equal(key, answer)
        result.update(subtype="cross_modal_qa",
                      modality=key.get("modality", "image" if key["kind"] == "peak_cxr" else "structured"))
    proofs = [p for p in key["proofs"] if "counterexample_hadm_id" not in p or
              p["counterexample_hadm_id"] == answer.get("counterexample_hadm_id")]
    cited = set(submission.get("evidence", []))
    complete, f1 = max((proof_score(p, cited, session) for p in proofs), default=(False, 0.0))
    return {**result, "answer": correct, "evidence_f1": f1, "joint": correct and complete}


def categorical(rows, actual, predicted, classes):
    counts = LabelCounts()
    for r in rows:
        counts.add({r[actual]}, {r[predicted]})
    return counts.categorical_metrics(classes)


def basic(rows):
    patients = defaultdict(list)
    for row in rows:
        patients[row["subject"]].append(row)
    result = {"n": len(rows), "patients": len(patients), "mean_calls": average(r["calls"] for r in rows)}
    for field in ("answer", "joint", "evidence_f1"):
        if rows and field not in rows[0]:
            continue
        result[field] = average(r[field] for r in rows)
        result["patient_mean_" + field] = average(average(r[field] for r in p) for p in patients.values())
    return result


def metrics(results):
    t1, t2 = (results[k] for k in ("task1", "task2"))
    pheno = [r for r in t1 if r["subtype"] == "phenotype"]
    qa = [r for r in t1 if r["subtype"] == "cross_modal_qa"]
    drugs = [d for r in t2 for d in r["rows"]]
    absent = [d for d in drugs if d["actual"] == "absent_both"]
    false_positives = sum(d["prediction"] != "absent_both" for d in absent)
    actions = categorical(drugs, "actual", "prediction", ACTIONS)
    return {
        "task1": {
            **basic(t1),
            "by_modality": {k: basic([r for r in t1 if r["modality"] == k]) for k in ("structured", "image")},
            "phenotype": {
                **basic(pheno),
                "course": categorical(pheno, "actual", "prediction", COURSES),
                "direction": categorical([r for r in pheno if r["direction"]], "direction", "predicted_direction", DIRECTIONS),
                "last_two_01": basic([r for r in pheno if r["actual"] in ("first_observed", "recurrent")]),
                "last_two_00": basic([r for r in pheno if r["last_negative"] and r["actual"] in ("never_observed", "prior_only")]),
                "history_changes_answer": basic([r for r in pheno if r["history_changes_answer"]]),
            },
            "cross_modal_qa": {
                **basic(qa),
                "by_modality": {k: basic([r for r in qa if r["modality"] == k]) for k in ("structured", "image")},
                "by_kind": {k: basic([r for r in qa if r["kind"] == k]) for k in TEMPLATES},
            },
        },
        "task2": {**basic(t2), "actions": actions,
                  "action_macro_f1": average(actions["by_class"][k]["f1"] for k in ACTIONS if k != "absent_both"),
                  "restart_f1": actions["by_class"]["restart"]["f1"],
                  "dose": categorical([d for d in drugs if d["dose"]], "dose", "predicted_dose", DOSES),
                  "absent_both": {"n": len(absent), "false_positives": false_positives,
                                  "false_positive_rate": quotient(false_positives, len(absent))},
                  "visible_citation_rate": average(d["evidence"] for d in drugs)},
    }


def jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def cases(directory, split="all"):
    prompts, keys = (jsonl(directory / filename) for filename in ("questions.jsonl", "ground_truth.jsonl"))
    for prompt, key in zip(prompts, keys, strict=True):
        if any(prompt[k] != key[k] for k in ("case_id", "subject_id", "hadm_id", "split", "kind", "task")):
            raise ValueError("Mismatched public prompt and scoring key")
        if split in ("all", key["split"]):
            yield prompt, key


def evaluate(directory, data_dir, pred_file, split="test", mode="full"):
    modes = MODES if mode == "compare" else (mode,)
    predictions = {}
    for row in jsonl(pred_file):
        pair = (row.get("mode", "full" if mode == "compare" else mode), row["case_id"])
        if pair in predictions:
            raise ValueError("Duplicate prediction for a case and history mode")
        predictions[pair] = row
    results = {m: defaultdict(list) for m in modes}
    with closing(connect(directory)) as db:
        for prompt, key in cases(directory, split):
            for m in modes:
                pred = predictions[m, key["case_id"]]
                session = ToolSession(db, prompt, data_dir, m)
                results[m][key["task"]].append(score_case(key, pred, session))
    report = {m: metrics(rows) for m, rows in results.items()}
    if mode == "compare":
        report["full_minus_last"] = {
            task: {k: full[k] - report["last"][task][k] if full[k] is not None else None
                   for k in ("answer", "joint", "patient_mean_answer", "patient_mean_joint")}
            for task, full in report["full"].items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark_dir", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("/home/a1866823/Project/Dataset/MIMIC-IV"))
    parser.add_argument("--pred_file", type=Path, required=True)
    parser.add_argument("--mode", choices=(*MODES, "compare"), default="full")
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="test")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.benchmark_dir, args.data_dir, args.pred_file, args.split, args.mode)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
