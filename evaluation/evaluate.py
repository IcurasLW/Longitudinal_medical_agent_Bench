#!/usr/bin/env python3
"""Score MIMIC-IV visit predictions with a JSONL interface and a train-only dummy baseline."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path

from preprocess.benchmark_rules import ACTION_CLASSES, DRUGS, DX_PREFIXES, QA_CLASSES, QA_LABS, T1_MASKS


DEPTHS = ("2", "3", ">=4")
DIAGNOSIS_MASKS = {"all_categories": "t2", "transition_acute_categories": "t2_transition"}
QA_MODALITIES = ("Lab", "CXR", "ECG")


def quotient(numerator, denominator):
    return numerator / denominator if denominator else None


def average(values):
    defined = [value for value in values if value is not None]
    return quotient(sum(defined), len(defined))


def binary_metrics(labels_and_probabilities):
    n = len(labels_and_probabilities)
    positives = sum(label for label, _ in labels_and_probabilities)
    negatives = n - positives
    if not n:
        return {"n": 0, "positives": 0, "auroc": None, "auprc": None, "brier_score": None, "ece": None}
    auc, ap, tp, seen = 0.0, 0.0, 0, 0
    bins = defaultdict(list)
    ranked = sorted(labels_and_probabilities, key=lambda pair: pair[1], reverse=True)
    for probability, group in groupby(ranked, key=lambda pair: pair[1]):
        labels = [int(label) for label, _ in group]
        new_positive = sum(labels)
        auc += (len(labels) - new_positive) * (tp + new_positive / 2)
        tp += new_positive
        seen += len(labels)
        ap += new_positive * tp / seen
        bins[min(int(probability * 10), 9)].extend((label, probability) for label in labels)
    return {"n": n, "positives": positives, "auroc": quotient(auc, positives * negatives),
            "auprc": quotient(ap, positives),
            "brier_score": sum((prob - label) ** 2 for label, prob in labels_and_probabilities) / n,
            "ece": sum(abs(sum(prob - label for label, prob in records)) for records in bins.values()) / n}


class LabelCounts:
    def __init__(self):
        self.actual = Counter()
        self.predicted = Counter()
        self.correct = Counter()
        self.n = 0

    def add(self, actual, predicted):
        self.actual.update(actual)
        self.predicted.update(predicted)
        self.correct.update(actual & predicted)
        self.n += 1

    def f1(self, key):
        return quotient(2 * self.correct[key], self.actual[key] + self.predicted[key])

    def multilabel_metrics(self):
        labels = self.actual.keys() | self.predicted.keys()
        macro_f1 = average(self.f1(key) for key in labels)
        micro_f1 = quotient(2 * sum(self.correct.values()), sum(self.actual.values()) + sum(self.predicted.values()))
        macro_recall = average(quotient(self.correct[key], self.actual[key]) for key in labels)
        micro_recall = quotient(sum(self.correct.values()), sum(self.actual.values()))
        return {"n": self.n, "macro_f1": macro_f1, "micro_f1": micro_f1,
                "macro_recall": macro_recall, "micro_recall": micro_recall}

    def categorical_metrics(self, classes):
        by_class = {key: {"n": self.actual[key], "predicted": self.predicted[key], "f1": self.f1(key)} for key in classes}
        return {"n": sum(self.actual.values()), "accuracy": quotient(sum(self.correct.values()), sum(self.actual.values())),
                "macro_f1": average(row["f1"] for row in by_class.values()), "by_class": by_class}


class VisitMetrics:
    def __init__(self, diagnosis_fields=DIAGNOSIS_MASKS):
        self.visits = 0
        self.binary = {key: [] for key in T1_MASKS}
        self.diagnosis = {key: LabelCounts() for key in diagnosis_fields}
        self.medications = LabelCounts()
        self.medication_visits = 0
        self.qa = {key: LabelCounts() for key in ("overall", *QA_MODALITIES)}

    def add(self, gt, pred):
        self.visits += 1
        masks = gt["task_mask"]
        for key, mask in T1_MASKS.items():
            if masks[mask]:
                probability = pred["task1"][key]
                if type(probability) not in {int, float} or not 0 <= probability <= 1:
                    raise ValueError(f"Task 1 expects a probability in [0, 1] for {key}")
                self.binary[key].append((gt["task1"][key], probability))
        if masks["t2"]:
            for key, metric in self.diagnosis.items():
                # Earlier benchmark exports used one common mask for both sets.
                if not masks.get(DIAGNOSIS_MASKS[key], masks["t2"]):
                    continue
                labels = pred["task2"].get(key, []) if key == "transition_acute_categories" else pred["task2"][key]
                if not isinstance(labels, list) or not set(labels) <= DX_PREFIXES.keys():
                    raise ValueError(f"Task 2 expects a list of diagnosis categories for {key}")
                metric.add(set(gt["task2"][key]), set(labels))
        if masks["t3"]:
            actions = gt["task3"]["medication_actions"]
            predictions = pred["task3"]["medication_actions"]
            if not predictions.keys() <= DRUGS.keys() or not set(predictions.values()) <= set(ACTION_CLASSES):
                raise ValueError("Task 3 expects supported medication classes and actions")
            for drug in actions.keys() | predictions.keys():
                actual, prediction = actions.get(drug), predictions.get(drug)
                if actual is None and prediction == "Continue":
                    continue
                self.medications.add({actual} if actual else set(), {prediction} if prediction else set())
            self.medication_visits += 1
        if masks["t4"]:
            predictions = pred["task4"]
            if not set(predictions.values()) <= set(QA_CLASSES):
                raise ValueError("Task 4 expects one of the three scored QA labels")
            for question in gt["task4"]:
                if question["scored"]:
                    predicted = predictions.get(question["qa_id"])
                    actual, answer = {question["label"]}, {predicted} if predicted else set()
                    self.qa["overall"].add(actual, answer)
                    self.qa[question["modality"]].add(actual, answer)

    def results(self):
        medication = self.medications.categorical_metrics(ACTION_CLASSES)
        return {"scored_visits": self.visits,
                "task1": {key: binary_metrics(pairs) for key, pairs in self.binary.items()},
                "task2": {key: metric.multilabel_metrics() for key, metric in self.diagnosis.items()},
                "task3": {"n_visits": self.medication_visits, "n_actions": medication["n"],
                          "action_macro_f1": medication["macro_f1"], "by_action": medication["by_class"],
                          "non_continue_f1": {key: medication["by_class"][key]["f1"] for key in ACTION_CLASSES if key != "Continue"}},
                "task4": {key: metric.categorical_metrics(QA_CLASSES) for key, metric in self.qa.items()}}


def truth_visits(gt_dir, split):
    for path in sorted(gt_dir.glob("p_*_gt.json")):
        truth = json.loads(path.read_text(encoding="utf-8"))
        if split in ("all", truth["split"]):
            for gt in truth["visits"]:
                if gt["visit_idx"] >= 2 and any(gt["task_mask"].values()):
                    yield truth["subject_id"], gt


def most_common(counts, default):
    return max(sorted(counts), key=counts.__getitem__) if counts else default


def make_dummy(gt_dir):
    positives, total = Counter(), Counter()
    diagnoses = {key: Counter() for key in DIAGNOSIS_MASKS}
    dx_count = Counter()
    medications, qa = defaultdict(Counter), defaultdict(Counter)
    for _, visit in truth_visits(gt_dir, "train"):
        masks = visit["task_mask"]
        for key, mask in T1_MASKS.items():
            if masks[mask]:
                total[key] += 1
                positives[key] += visit["task1"][key]
        for key, mask in DIAGNOSIS_MASKS.items():
            if masks.get(mask, masks["t2"]):
                dx_count[key] += 1
                diagnoses[key].update(visit["task2"][key])
        if masks["t3"]:
            for drug, action in visit["task3"]["medication_actions"].items():
                medications[drug][action] += 1
        if masks["t4"]:
            for question in visit["task4"]:
                if question["scored"]:
                    qa[question["modality"]][question["label"]] += 1
    task1 = {key: positives[key] / total[key] if total[key] else 0.5 for key in T1_MASKS}
    task2 = {key: sorted(label for label, n in counts.items() if n * 2 >= dx_count[key]) for key, counts in diagnoses.items()}
    task3 = {"medication_actions": {drug: most_common(medications[drug], "Continue") for drug in DRUGS}}
    qa_modes = {mode: most_common(qa[mode], "Chronic_Stable") for mode in QA_MODALITIES}

    def predict(hid):
        task4 = {f"{hid}:lab:{name}": qa_modes["Lab"] for name in QA_LABS}
        task4.update({f"{hid}:cxr": qa_modes["CXR"], f"{hid}:ecg": qa_modes["ECG"]})
        return {"task1": task1, "task2": task2, "task3": task3, "task4": task4}

    return predict


def load_predictions(path):
    predictions = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                key = int(row["subject_id"]), int(row["hadm_id"])
                if key in predictions:
                    raise ValueError(f"Duplicate prediction key at JSONL line {line_number}")
                predictions[key] = row
    return predictions


def evaluate(gt_dir, split, pred_file=None, dummy=False):
    if not next(gt_dir.glob("p_*_gt.json"), None):
        raise ValueError("Ground-truth directory contains no patient files")
    diagnosis_fields = ["all_categories"]
    if dummy:
        predict = make_dummy(gt_dir)
        diagnosis_fields.append("transition_acute_categories")
    else:
        predictions = load_predictions(pred_file)
        if any("transition_acute_categories" in row.get("task2", {}) for row in predictions.values()):
            diagnosis_fields.append("transition_acute_categories")
    metrics = {name: VisitMetrics(diagnosis_fields) for name in ("overall", *DEPTHS)}
    missing = 0
    for sid, truth in truth_visits(gt_dir, split):
        hid, idx = truth["hadm_id"], truth["visit_idx"]
        pred = predict(hid) if dummy else predictions.get((sid, hid))
        if pred is None:
            missing += 1
            continue
        metrics["overall"].add(truth, pred)
        metrics[str(idx) if idx < 4 else ">=4"].add(truth, pred)
    if missing:
        raise ValueError(f"Prediction JSONL is missing {missing} scored visits in the selected split")
    return {"split": split, "prediction_source": "dummy_train_prevalence" if dummy else "jsonl",
            "overall": metrics["overall"].results(),
            "by_visit_depth": {depth: metrics[depth].results() for depth in DEPTHS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt_dir", type=Path, required=True)
    prediction = parser.add_mutually_exclusive_group(required=True)
    prediction.add_argument("--pred_file", type=Path)
    prediction.add_argument("--dummy_baseline", action="store_true")
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="test")
    parser.add_argument("--output", type=Path, help="Write the same metrics JSON to a file.")
    args = parser.parse_args()
    report = evaluate(args.gt_dir, args.split, args.pred_file, args.dummy_baseline)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
