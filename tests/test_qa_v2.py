"""Synthetic longitudinal records for the six evidence checks."""

from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
from types import SimpleNamespace
import unittest

from preprocess.qa_v2 import TEMPLATES, order_key, questions


def fixture():
    patient = {"patient_meta": {"subject_id": 10, "gender": "F", "anchor_age": 60, "split": "test"},
               "outpatient_records": {"ecg": [], "cxr": []}, "visits": []}
    source = SimpleNamespace(labs={}, beta={}, effusion=lambda study: int(study["study_id"] == 201))
    for i, (cr, k, hr, qt) in enumerate([(3, 4.2, 60, 410), (2, 5.0, 90, 448), (1, 4.4, 70, 450)], 1):
        at = datetime(2100, i, 1)
        tests = {}
        for j, (name, value) in enumerate([("Creatinine", cr), ("Potassium", k), ("Hemoglobin", 10)]):
            lab = {"name": name, "event_id": 10 * i + j, "value": value, "unit": "test",
                   "ref_low": 12, "charttime": at, "available_at": at}
            tests[name] = dict.fromkeys(("first", "last", "max"), lab)
            source.labs[i, name] = [lab]
        ecg = {"study_id": 100 + i, "ecg_time": at, "intervals": {"hr_bpm": hr, "qtc_bazett_ms": qt}}
        cxr = {"study_id": 200 + i, "charttime": at, "image_paths": ["test.jpg"], "view_position": ["AP"]}
        med = {"drug_class": "Beta_Blockers", "ingredient": "atenolol", "route": "PO", "starttime": at, "hadm_id": i}
        source.beta[i] = [order_key(med)]
        patient["visits"].append({
            "visit_meta": {"hadm_id": i, "visit_idx": i, "is_index_visit": i == 1,
                           "eval_eligible": i == 3, "t_cut": at + timedelta(hours=1)},
            "current_input": {"ecg": [ecg], "cxr": [cxr], "labs": [tests["Potassium"]["first"]]},
            "completed_visit_summary": {"available_after": at + timedelta(days=1), "procedures": [],
                                        "lab_trajectories": tests, "tail_meds": [med], "ecg": [ecg],
                                        "cxr": [cxr], "icu": [{"stay_id": i, "intime": at + timedelta(minutes=i)}]},
        })
    return patient, source


class TestQuestions(unittest.TestCase):
    def setUp(self):
        self.patient, self.source = fixture()
        self.first, self.second, self.current = [v["completed_visit_summary"] for v in self.patient["visits"]]

    def build(self):
        self.skipped = Counter()
        result = {}
        for q, key in questions(self.patient, self.source, self.skipped):
            self.assertEqual(q["qa_id"], key["qa_id"])
            self.assertNotIn("answer", q)
            self.assertNotIn("evidence", q)
            self.assertTrue(key["evidence"]["history_hadm_ids"])
            result[q["kind"]] = key["answer"]
        return result

    def test_complete_history(self):
        a = self.build()
        self.assertEqual(set(a), set(TEMPLATES))
        self.assertEqual(a["peak_qtc"], {"target_hadm_id": 1, "qtc": "higher"})
        self.assertEqual(a["icu_cxr"]["shorter_hadm_id"], 1)
        self.assertEqual(a["nearest"], {"potassium_hadm_id": 1, "qtc_hadm_id": 2, "same_visit": False})
        self.assertEqual(a["beta_count"], {"count": 2, "lower_hr_hadm_ids": [1]})
        self.assertEqual(a["hemoglobin_claim"], {"supported": False, "valid_counterexamples": [1]})
        self.assertEqual(a["peak_cxr"], {"target_hadm_id": 1, "past_effusion": 1, "current_effusion": 0})

    def test_peak_tie_removes_both_dependent_types(self):
        self.second["lab_trajectories"]["Creatinine"]["max"]["value"] = 3
        self.assertEqual(set(TEMPLATES) - self.build().keys(), {"peak_qtc", "peak_cxr"})

    def test_missing_peak_observation(self):
        del self.second["lab_trajectories"]["Creatinine"]
        self.assertNotIn("peak_qtc", self.build())
        self.assertNotIn("peak_cxr", self.build())

    def test_tied_intervals(self):
        self.second["icu"][0]["intime"] -= timedelta(minutes=1)
        self.assertNotIn("icu_cxr", self.build())

    def test_missing_icu_time(self):
        self.first["icu"][0]["intime"] = None
        self.assertNotIn("icu_cxr", self.build())

    def test_simultaneous_events(self):
        self.first["icu"][0]["intime"] = self.first["cxr"][0]["charttime"]
        self.assertNotIn("icu_cxr", self.build())

    def test_exact_decimal_tie(self):
        self.current["lab_trajectories"]["Potassium"]["first"]["value"] = 4.6
        self.assertNotIn("nearest", self.build())
        self.assertEqual(self.skipped["nearest", "tied_potassium"], 1)

    def test_lab_disagreement_at_same_time(self):
        rows = self.source.labs[2, "Potassium"]
        rows.append({**rows[0], "event_id": 999, "value": 8})
        self.assertNotIn("nearest", self.build())

    def test_missing_prescription_source(self):
        del self.source.beta[2]
        self.assertNotIn("beta_count", self.build())

    def test_inconsistent_prescription_summary(self):
        self.second["tail_meds"][0]["ingredient"] = "metoprolol"
        self.assertNotIn("beta_count", self.build())

    def test_missing_reference_even_with_a_counterexample(self):
        self.second["lab_trajectories"]["Hemoglobin"]["first"]["ref_low"] = None
        self.assertNotIn("hemoglobin_claim", self.build())

    def test_unresolved_image_label(self):
        for value in (-1, None):
            self.source.effusion = lambda study: value
            self.assertNotIn("peak_cxr", self.build())

    def test_every_counterexample_is_valid(self):
        self.second["ecg"][0]["intervals"]["hr_bpm"] = 70
        claim = self.build()["hemoglobin_claim"]
        self.assertEqual(claim, {"supported": False, "valid_counterexamples": [1, 2]})

    def test_no_study_after_cutoff(self):
        self.current["ecg"][0]["ecg_time"] += timedelta(days=1)
        self.assertEqual(self.build().keys(), {"icu_cxr", "peak_cxr"})

    def test_tied_ecgs_never_use_study_id_to_decide(self):
        self.first["ecg"].append({**self.first["ecg"][0], "study_id": 999})
        self.assertEqual(self.build().keys(), {"icu_cxr", "peak_cxr"})

    def test_missing_measurement_does_not_change_target(self):
        del self.first["ecg"][0]["intervals"]["qtc_bazett_ms"]
        a = self.build()
        self.assertNotIn("peak_qtc", a)
        self.assertIn("peak_cxr", a)

    def test_later_result_cannot_break_an_answer(self):
        before = self.build()
        current = self.source.labs[3, "Potassium"]
        current.append({**current[0], "event_id": 998, "value": 6, "available_at": datetime(2100, 3, 2)})
        self.assertEqual(self.build(), before)

    def test_no_repeated_icu_pairs(self):
        other = deepcopy(self.patient["visits"][-1])
        other["visit_meta"].update(hadm_id=4, visit_idx=4, t_cut=datetime(2100, 4, 1))
        self.current["icu"] = []
        self.patient["visits"].append(other)
        self.build()
        self.assertEqual(self.skipped["icu_cxr", "repeated_pair"], 1)
