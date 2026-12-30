"""Boundary conditions for v2 labels, tool isolation, evidence and metrics."""

from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from evaluation.evaluate_v2 import metrics, score_case
from preprocess.benchmark_rules import DRUGS
from preprocess.tasks_v2 import LAB_UNITS, dose_direction, medication_target, phenotype, rx_id
from preprocess.tools_v2 import SCHEMA, ToolSession, project
from preprocess.verify_v2 import reference


def series(values, name="Potassium"):
    rows = [{"event_id": i, "name": name, "unit": LAB_UNITS[name], "value": v, "ref_low": 3.5, "ref_high": 5.0}
            for i, v in enumerate(values, 1)]
    return {"history": [{"completed_visit_summary": {"lab_trajectories": {name: {"first": row}}}}
                        for row in rows[:-1]], "current_input": {"labs": [rows[-1]]}}


def med(hid, dose=10, ingredient="a", drug="Beta_Blockers", route="PO"):
    return {"hadm_id": hid, "ingredient": ingredient, "route": route, "drug_class": drug,
            "daily_dose": dose, "daily_unit": "mg", "starttime": "2100-01-01 10:00:00"}


def medication_case(visits, missing=()):
    records = [{"visit_meta": {"hadm_id": i, "visit_idx": i}, "completed_visit_summary": {"tail_meds": meds}}
               for i, meds in enumerate(visits, 1)]
    covered = {i: i not in missing for i in range(1, len(records) + 1)}
    return medication_target({"history": records[:-1]}, records[-1], covered)


class PhenotypeTests(unittest.TestCase):
    def test_complete_sequences_and_recent_direction(self):
        for vals, label, direction in [
            ([4, 4, 5], "never_observed", None), ([4, 4, 6], "first_observed", "worsening"),
            ([6, 4, 6], "recurrent", "worsening"), ([6, 6, 6], "ongoing", "stable"),
            ([6, 4, 4], "prior_only", "stable"), ([6, 6, 4], "prior_only", "improving")]:
            result = phenotype(series(vals), "Potassium")
            self.assertEqual(result["answer"], {"course": label, "direction": direction})
        self.assertEqual(phenotype(series([6, 4, 6]), "Potassium")["recent_course"], "first_observed")

    def test_distance_uses_each_measurements_reference(self):
        v = series([4, 5.2, 5.3])
        v["current_input"]["labs"][0]["ref_high"] = 5.1
        self.assertEqual(phenotype(v, "Potassium")["answer"]["direction"], "stable")
        self.assertTrue(phenotype(series([4, 2, 7]), "Potassium")["direction_masked"])

    def test_one_sided_and_missing(self):
        for name, values in [("Creatinine", [2, 4, 4]), ("Hemoglobin", [7, 4, 4])]:
            self.assertEqual(phenotype(series(values, name), name)["answer"]["course"], "never_observed")
        self.assertEqual(phenotype(series([4, 5]), "Potassium")["status"], "short_history")
        for key, value in [("unit", "other"), ("ref_low", None), ("ref_high", None), ("value", None)]:
            v = series([4, 5, 6])
            v["current_input"]["labs"][0][key] = value
            self.assertEqual(phenotype(v, "Potassium")["status"], "insufficient_evidence")


class MedicationTests(unittest.TestCase):
    def test_exposure_and_coverage(self):
        example = medication_case([[med(1)], [], [med(3)]])
        targets = example["answer"]["medications"]
        self.assertEqual(set(targets), set(DRUGS))
        self.assertEqual(targets["Beta_Blockers"]["action"], "restart")
        self.assertNotIn(rx_id(med(3)), targets["Beta_Blockers"]["evidence"])
        self.assertEqual(targets["Metformin"]["action"], "absent_both")
        self.assertEqual(medication_case([[], [], [med(3)]])["answer"]["medications"]["Beta_Blockers"]["action"],
                         "first_recorded")
        self.assertEqual(medication_case([[], [], [med(3)]], [1])["masked"], ["Beta_Blockers"])
        self.assertEqual(medication_case([[med(1)], []], [2])["status"], "missing_prescription_coverage")

    def test_change_and_combination(self):
        for after, expected in [([], "stop"), ([med(2, 20)], "continue"), ([med(2, ingredient="b")], "switch")]:
            self.assertEqual(medication_case([[med(1)], after])["answer"]["medications"]["Beta_Blockers"]["action"], expected)
        result = medication_case([[med(1)], [med(2), med(2, ingredient="b")]])
        self.assertIn("Beta_Blockers", result["complex_classes"])
        self.assertIsNone(result["answer"]["medications"]["Beta_Blockers"]["dose_direction"])

    def test_inclusive_fifty_percent(self):
        for dose, label in [(5, "down"), (15, "up"), (14.99, "within_band"), (5.01, "within_band"), (None, None)]:
            self.assertEqual(dose_direction([med(1)], [med(2, dose)]), label)
        for new in (med(2, route="NG"), med(2, ingredient="b"), {**med(2), "daily_unit": "units"}):
            self.assertIsNone(dose_direction([med(1)], [new]))


class ToolAndScoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT INTO windows VALUES(1, 3, '[1, 2]')")
        self.prompt = {"case_id": "example", "subject_id": 1, "hadm_id": 3, "task": "task1", "kind": "Potassium"}
        self.key = {**self.prompt, **phenotype(series([4, 4, 6]), "Potassium")}
        for i in (1, 2, 3):
            rows = [{"ref": f"lab:{i}", "hadm_id": i, "source": "labs", "position": "first",
                     "name": "Potassium", "value": 6 if i == 3 else 4},
                    {"ref": f"cxr:{i}", "hadm_id": i, "source": "cxr", "study_id": str(i)}]
            block = {"rows": rows, "visit": {"hadm_id": i, "ref": f"coverage:{i}", "prescription_coverage": True},
                     "media": {f"cxr:{i}": ["image.jpg"]}}
            self.db.execute("INSERT INTO records VALUES(1,?,?,?)", (i, "current" if i == 3 else "past", json.dumps(block)))
        (self.root / "image.jpg").write_bytes(b"test")

    def session(self, mode="full"):
        return ToolSession(self.db, self.prompt, self.root, mode)

    def test_scoped_history_and_aggregates(self):
        for mode, ids in [("current", []), ("last", [2]), ("full", [1, 2])]:
            s = self.session(mode)
            self.assertEqual([r["hadm_id"] for r in s.list_visits()], ids)
            result = s.query_records("labs", aggregate="max", field="value")
            self.assertEqual(result["rows"][0]["max"], 6)
            self.assertEqual(len(result["rows"][0]["event_ids"]), len(ids) + 1)
            self.assertEqual(len(s.trace), 2)
        with self.assertRaises(ValueError):
            self.session("last").query_records("labs", hadm_ids=[1])
        with self.assertRaises(ValueError):
            self.session("current").open_study(1)
        with self.assertRaises(ValueError):
            self.session().call("_log")

    def test_projection_hides_reports(self):
        r = {"study_id": 4, "charttime": "2100-01-01", "view_position": [], "image_paths": [],
             "chexpert": {}, "cxr_report": "hidden"}
        block = project(2, {"labs": [], "ecg": [], "cxr": [r], "prior_tail_meds": [med(1)]})
        self.assertEqual(set(block["rows"][0]), {"study_id", "source", "ref", "hadm_id", "charttime", "view_position"})

    def test_unseen_citations_do_not_score(self):
        pred = reference(self.key)
        self.assertTrue(score_case(self.key, pred, self.session())["joint"])
        for mode in ("last", "current"):
            score = score_case(self.key, pred, self.session(mode))
            self.assertTrue(score["answer"])
            self.assertFalse(score["joint"])
        pred["calls"] = []
        self.assertFalse(score_case(self.key, pred, self.session())["joint"])

    def test_image_requires_open_and_supports_equivalent_proofs(self):
        key = {**self.prompt, "task": "task1", "subtype": "cross_modal_qa", "kind": "peak_cxr", "modality": "image",
               "answer": {"ok": True},
               "proofs": [{"groups": [["lab:1", "lab:2"], ["cxr:3"]], "open": ["cxr:3"]}]}
        pred = reference(key)
        pred["calls"][1]["args"]["filters"] = {}
        pred["evidence"][0] = "lab:2"
        self.assertTrue(score_case(key, pred, self.session())["joint"])
        pred["calls"].pop()
        self.assertFalse(score_case(key, pred, self.session())["joint"])

    def test_counterexample_and_citations_must_match(self):
        key = {**self.prompt, "task": "task1", "subtype": "cross_modal_qa", "kind": "hemoglobin_claim",
               "modality": "structured",
               "answer": {"supported": False, "valid_counterexamples": [1, 2]},
               "proofs": [{"groups": [[f"lab:{i}"]], "counterexample_hadm_id": i} for i in (1, 2)]}
        pred = reference(key)
        pred["calls"][1]["args"]["filters"] = {}
        pred["answer"]["counterexample_hadm_id"] = 2
        self.assertFalse(score_case(key, pred, self.session())["joint"])
        pred["evidence"] = ["lab:2"]
        self.assertTrue(score_case(key, pred, self.session())["joint"])

    def test_eight_required_and_false_positives(self):
        key = {**self.prompt, "task": "task2", "kind": "medications", **medication_case([[], [], []])}
        pred = reference(key)
        pred["answer"]["medications"]["CCB"]["action"] = "stop"
        rows = defaultdict(list)
        rows["task1"].append(score_case(self.key, reference(self.key), self.session()))
        qa_key = {**self.prompt, "task": "task1", "subtype": "cross_modal_qa", "kind": "peak_cxr", "modality": "image",
                  "answer": {"ok": True}, "proofs": [{"groups": [["lab:1"], ["cxr:3"]], "open": ["cxr:3"]}]}
        qa_pred = reference(qa_key)
        qa_pred["calls"][1]["args"]["filters"] = {}
        rows["task1"].append(score_case(qa_key, qa_pred, self.session()))
        rows["task2"].append(score_case(key, pred, self.session()))
        report = metrics(rows)
        self.assertEqual(set(report), {"task1", "task2"})
        self.assertEqual(report["task1"]["n"], 2)
        self.assertEqual(report["task1"]["phenotype"]["n"], 1)
        self.assertEqual(report["task1"]["cross_modal_qa"]["n"], 1)
        self.assertEqual(report["task2"]["absent_both"]["false_positives"], 1)
        bad = deepcopy(pred)
        del bad["answer"]["medications"]["CCB"]
        with self.assertRaises(ValueError):
            score_case(key, bad, self.session())
