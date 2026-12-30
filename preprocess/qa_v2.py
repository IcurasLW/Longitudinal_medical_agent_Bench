"""Evidence and answer rules for the six longitudinal QA templates in benchmark_v2.md."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from itertools import islice
from math import isfinite

from .benchmark_rules import has_ecg_artifact, snapshot, timestamp


class SkipQuestion(Exception):
    """A question's required evidence is missing or ambiguous."""


def require(condition, reason):
    if not condition:
        raise SkipQuestion(reason)


def unique_min(pairs, reason):
    best = min(score for score, _ in pairs)
    winners = [key for score, key in pairs if score == best]
    require(len(winners) == 1, reason)
    return winners[0]


@dataclass
class Visit:
    hid: int
    until: datetime
    data: dict

    def records(self, source):
        # An empty list records no events. An unavailable source cannot establish absence.
        rows = self.data.get(source)
        require(rows is not None, f"missing_{source}_coverage")
        return rows

    def boundary(self, kind, last=False):
        time, key = {"icu": ("intime", "stay_id"), "cxr": ("charttime", "study_id"),
                     "ecg": ("ecg_time", "study_id")}[kind]
        rows = self.records(kind)
        require(rows, f"missing_{kind}")
        if kind == "ecg":
            rows = [row for row in rows if not has_ecg_artifact(row)]
            require(rows, "ecg_artifact")
        require(all(row.get(time) and timestamp(row[time]) <= self.until for row in rows),
                f"invalid_{kind}_time")
        edge = (max if last else min)(timestamp(row[time]) for row in rows)
        matches = [row for row in rows if timestamp(row[time]) == edge]
        require(len(matches) == 1, f"tied_{kind}_time")
        require(matches[0].get(key), f"missing_{kind}_id")
        return matches[0]

    def ecg(self, measure, last=False):
        row = self.boundary("ecg", last)
        value = row["intervals"].get(measure)
        require(value is not None and isfinite(value) and value > 0, "missing_ecg_measurement")
        return row["study_id"], value


class EvidenceQA:
    def __init__(self, view, cutoff, sources):
        self.past = [Visit(v["visit_meta"]["hadm_id"], timestamp(v["completed_visit_summary"]["available_after"]),
                           v["completed_visit_summary"]) for v in view["history"]]
        self.now = Visit(view["visit_meta"]["hadm_id"], timestamp(cutoff), view["current_input"])
        self.sources = sources

    def lab(self, visit, name, position):
        if visit is self.now:
            rows = [r for r in visit.data["labs"] if r["name"] == name]
            require(len(rows) == 1, "missing_current_lab")
            lab = rows[0]
        else:
            lab = visit.data["lab_trajectories"].get(name, {}).get(position)
        require(lab and lab.get("event_id") and lab.get("unit") and lab.get("value") is not None
                and isfinite(lab["value"]), "missing_lab")
        chart, available = timestamp(lab["charttime"]), timestamp(lab["available_at"])
        require(chart and available and chart <= available <= visit.until, "late_lab")
        # A first/last summary alone cannot reveal conflicting results at the same time.
        rows = [r for r in self.sources.labs.get((visit.hid, name), ()) if r["available_at"] <= visit.until]
        require(rows and all(r.get("unit") == lab["unit"] and r.get("value") is not None
                             and isfinite(r["value"]) for r in rows),
                "incomplete_lab_source")
        if position == "max":
            peak = max(r["value"] for r in rows)
            rows = [r for r in rows if r["value"] == peak]
        else:
            edge = (min if position == "first" else max)(r["charttime"] for r in rows)
            rows = [r for r in rows if r["charttime"] == edge]
        fields = ("value", "ref_low") if name == "Hemoglobin" else ("value",)
        require(all(r.get(k) == lab.get(k) for r in rows for k in fields), "ambiguous_lab")
        require(any(r["event_id"] == lab["event_id"] and r["charttime"] == chart
                    and r["available_at"] == available for r in rows), "unmatched_lab")
        return lab

    def peak(self):
        require(len(self.past) >= 2, "short_history")
        peaks = [self.lab(v, "Creatinine", "max") for v in self.past]
        require(len({r["unit"] for r in peaks}) == 1, "mixed_units")
        target = unique_min([(-r["value"], v) for v, r in zip(self.past, peaks)], "tied_peak")
        evidence = [{"hadm_id": v.hid, "event_id": r["event_id"]} for v, r in zip(self.past, peaks)]
        return target, evidence

    def peak_qtc(self):
        target, peaks = self.peak()
        past_id, old = target.ecg("qtc_bazett_ms", last=True)
        now_id, now = self.now.ecg("qtc_bazett_ms")
        require(past_id != now_id, "duplicate_ecg")
        direction = "higher" if now > old else "lower" if now < old else "equal"
        return ({"target_hadm_id": target.hid, "qtc": direction},
                {"peaks": peaks, "past_ecg": past_id, "current_ecg": now_id})

    def icu_cxr(self):
        matches = (v for v in reversed(self.past) if v.records("icu") and v.records("cxr"))
        pairs = list(islice(matches, 2))
        require(len(pairs) == 2, "short_icu_cxr_history")
        gaps, evidence = [], []
        for v in reversed(pairs):
            icu, cxr = v.boundary("icu"), v.boundary("cxr")
            delta = (timestamp(cxr["charttime"]) - timestamp(icu["intime"])).total_seconds()
            require(delta != 0, "simultaneous_icu_cxr")
            gaps.append({"hadm_id": v.hid, "first": "cxr" if delta < 0 else "icu", "seconds": abs(delta)})
            evidence.append({"hadm_id": v.hid, "study_id": cxr["study_id"], "stay_id": icu["stay_id"]})
        closer = unique_min([(r["seconds"], r["hadm_id"]) for r in gaps], "tied_intervals")
        return {"intervals": gaps, "shorter_hadm_id": closer}, {"pairs": evidence}

    def ecg_history(self):
        return [v for v in self.past if v.records("ecg")]

    def nearest(self):
        current = self.lab(self.now, "Potassium", "first")
        now_id, qtc = self.now.ecg("qtc_bazett_ms")
        potassium, intervals, evidence = [], [], []
        for v in self.ecg_history():
            lab = self.lab(v, "Potassium", "last")
            require(lab["unit"] == current["unit"], "mixed_units")
            study, old = v.ecg("qtc_bazett_ms", last=True)
            potassium.append((abs(Decimal(str(current["value"])) - Decimal(str(lab["value"]))), v.hid))
            intervals.append((abs(Decimal(str(qtc)) - Decimal(str(old))), v.hid))
            evidence.append({"hadm_id": v.hid, "event_id": lab["event_id"], "study_id": study})
        require(len(evidence) >= 2, "short_paired_history")
        k = unique_min(potassium, "tied_potassium")
        e = unique_min(intervals, "tied_qtc")
        return ({"potassium_hadm_id": k, "qtc_hadm_id": e, "same_visit": k == e},
                {"current_lab": current["event_id"], "current_ecg": now_id, "history": evidence})

    def beta_count(self):
        now_id, hr = self.now.ecg("hr_bpm")
        lower, evidence, screened = [], [], []
        for v in self.ecg_history():
            require(v.hid in self.sources.beta, "missing_prescription_coverage")
            screened.append(v.hid)
            orders = self.sources.beta[v.hid]
            visible = [r for r in v.records("tail_meds") if r["drug_class"] == "Beta_Blockers"]
            require(all(r["hadm_id"] == v.hid and r["route"] and r["ingredient"]
                        and r["starttime"] and timestamp(r["starttime"]) <= v.until for r in visible),
                    "incomplete_medication")
            require(orders == [order_key(r) for r in visible], "unmatched_medications")
            if orders:
                study, old = v.ecg("hr_bpm", last=True)
                evidence.append({"hadm_id": v.hid, "orders": orders, "study_id": study})
                if old < hr:
                    lower.append(v.hid)
        require(len(evidence) >= 2, "short_beta_history")
        return ({"count": len(evidence), "lower_hr_hadm_ids": lower},
                {"current_ecg": now_id, "prescriptions_checked": screened, "matches": evidence})

    def hemoglobin_claim(self):
        now_id, hr = self.now.ecg("hr_bpm")
        counterexamples, evidence, screened = [], [], []
        for v in self.ecg_history():
            lab = self.lab(v, "Hemoglobin", "first")
            require(lab.get("ref_low") is not None and isfinite(lab["ref_low"]), "missing_reference")
            screened.append({"hadm_id": v.hid, "event_id": lab["event_id"]})
            if lab["value"] < lab["ref_low"]:
                study, old = v.ecg("hr_bpm")
                evidence.append({"hadm_id": v.hid, "event_id": lab["event_id"], "study_id": study})
                if old <= hr:
                    counterexamples.append(v.hid)
        require(len(evidence) >= 2, "short_low_hb_history")
        return ({"supported": not counterexamples, "valid_counterexamples": counterexamples},
                {"current_ecg": now_id, "first_hemoglobin": screened, "matches": evidence})

    def peak_cxr(self):
        target, peaks = self.peak()
        old, now = target.boundary("cxr", last=True), self.now.boundary("cxr")
        require(old["study_id"] != now["study_id"], "duplicate_cxr")
        labels = [self.sources.effusion(r) for r in (old, now)]
        require(all(x in (0, 1) for x in labels), "unclear_effusion")
        return ({"target_hadm_id": target.hid, "past_effusion": labels[0], "current_effusion": labels[1]},
                {"peaks": peaks, "past_cxr": old["study_id"], "current_cxr": now["study_id"]})


def order_key(row):
    return {"ingredient": row["ingredient"], "route": row["route"],
            "starttime": timestamp(row["starttime"]).isoformat()}


TEMPLATES = {
    "peak_qtc": (
        "Which prior admission had the highest peak creatinine? Compared with the last valid ECG from that admission, "
        "is the QTc on the first valid ECG of the current admission higher, lower, or equal?"
    ),
    "icu_cxr": (
        "Consider the two most recent prior admissions that had both an ICU stay and a chest X-ray (CXR). "
        "In each admission, did the first ICU admission or the first CXR occur earlier, what is the absolute time interval "
        "in seconds between them, and which admission had the shorter interval?"
    ),
    "nearest": (
        "Among prior admissions that have a valid ECG, which admission had the last potassium value closest to the first "
        "potassium value of the current admission, and which admission had the last valid ECG QTc closest to the first "
        "valid ECG QTc of the current admission? Are they the same admission?"
    ),
    "beta_count": (
        "How many prior admissions had both an ECG and a Beta_Blockers order within the 48 hours before discharge? "
        "Among those admissions, which ones had a last valid ECG heart rate lower than the first valid ECG heart rate "
        "of the current admission?"
    ),
    "hemoglobin_claim": (
        "Consider all prior admissions that had an ECG and a first hemoglobin below the lower reference limit. "
        "Is it true that the first valid ECG heart rate in every such admission was strictly higher than the first valid "
        "ECG heart rate of the current admission? If not, provide one counterexample admission."
    ),
    "peak_cxr": (
        "Which prior admission had the highest peak creatinine? Determine whether pleural effusion is present (1) or "
        "absent (0) on the last CXR of that prior admission and on the first CXR of the current admission."
    ),
}


def decision_windows(patient, sources, skipped):
    """Share one point-in-time view across the three tasks."""
    seen_pairs = set()
    subject = patient["patient_meta"]
    for visit in patient["visits"][1:]:
        meta = visit["visit_meta"]
        if not meta["eval_eligible"]:
            continue
        view = snapshot(patient, meta["visit_idx"], include_qa=False)
        qa = EvidenceQA(view, meta["t_cut"], sources)
        pairs = []
        for name, prompt in TEMPLATES.items():
            try:
                answer, evidence = getattr(qa, name)()
                if name == "icu_cxr":
                    pair = tuple(r["study_id"] for r in evidence["pairs"])
                    require(pair not in seen_pairs, "repeated_pair")
                    seen_pairs.add(pair)
            except SkipQuestion as exc:
                skipped[name, str(exc)] += 1
                continue
            key = {"qa_id": f"{meta['hadm_id']}:v2:{name}", "kind": name,
                   "subject_id": subject["subject_id"], "hadm_id": meta["hadm_id"],
                   "visit_idx": meta["visit_idx"], "split": subject["split"]}
            evidence["history_hadm_ids"] = [v.hid for v in qa.past]
            pairs.append(({**key, "question": prompt}, {**key, "answer": answer, "evidence": evidence}))
        yield visit, view, pairs


def questions(patient, sources, skipped):
    for _, _, pairs in decision_windows(patient, sources, skipped):
        yield from pairs
