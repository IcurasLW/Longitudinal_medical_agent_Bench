"""Deterministic v2 targets and the visible records that support them."""

from decimal import Decimal
from math import isfinite

from .benchmark_rules import DRUGS, timestamp
from .qa_v2 import order_key


PHENOTYPES = {
    "Creatinine": "creatinine above the upper reference limit",
    "Hemoglobin": "hemoglobin below the lower reference limit",
    "Potassium": "potassium outside the reference interval",
}
LAB_UNITS = {"Creatinine": "mg/dL", "Hemoglobin": "g/dL", "Potassium": "mEq/L"}
COURSES = ("never_observed", "first_observed", "recurrent", "ongoing", "prior_only")
DIRECTIONS = ("worsening", "improving", "stable")
ACTIONS = ("first_recorded", "restart", "stop", "continue", "switch", "absent_both")
DOSES = ("up", "down", "within_band")


def lab_id(row):
    return f"lab:{row['event_id']}"


def rx_id(row):
    return f"rx:{row['hadm_id']}:{row['ingredient']}:{row['route']}:{timestamp(row['starttime']).isoformat()}"


def deviation(name, row):
    """Signed distance from the relevant reference limit. A normal value has distance zero."""
    low, value, high = (Decimal(str(row[k])) for k in ("ref_low", "value", "ref_high"))
    if name != "Creatinine" and value < low:
        return value - low
    if name != "Hemoglobin" and value > high:
        return value - high
    return Decimal(0)


def course(values):
    if not values[-1]:
        return "prior_only" if any(values[:-1]) else "never_observed"
    if values[-2]:
        return "ongoing"
    return "recurrent" if any(values[:-2]) else "first_observed"


def phenotype(view, name):
    history = view["history"]
    if len(history) < 2:
        return {"status": "short_history"}
    rows = [v["completed_visit_summary"]["lab_trajectories"].get(name, {}).get("first") for v in history]
    rows.append(next((r for r in view["current_input"]["labs"] if r["name"] == name), None))
    if any(r is None or r["unit"] != LAB_UNITS[name] or not r["event_id"]
           or any(r[k] is None or not isfinite(r[k]) for k in ("value", "ref_low", "ref_high"))
           or r["ref_low"] > r["ref_high"] for r in rows):
        return {"status": "insufficient_evidence"}
    values = [deviation(name, r) for r in rows]
    label = course(values)
    prev, now = values[-2:]
    flip = name == "Potassium" and prev * now < 0
    direction = None
    if not flip and label != "never_observed":
        delta = abs(now) - abs(prev)
        direction = "worsening" if delta > 0 else "improving" if delta < 0 else "stable"
    # Each group requires one reference. An earlier positive can have several witnesses.
    refs = [lab_id(r) for r in rows]
    required = refs if label in ("never_observed", "first_observed") else refs[-2:]
    groups = [[r] for r in required]
    if label in ("recurrent", "prior_only") and not prev:
        groups.append([r for r, d in zip(refs[:-2], values[:-2]) if d])
    return {"status": "scored", "answer": {"course": label, "direction": direction},
            "proofs": [{"groups": groups}], "direction_masked": flip, "sequence": refs,
            "recent_course": course(values[-2:]), "last_negative": not prev}


def dose_direction(before, after):
    if len(before) != 1 or len(after) != 1:
        return None
    a, b = before[0], after[0]
    if any(not a[k] or a[k] != b[k] for k in ("ingredient", "route", "daily_unit")):
        return None
    doses = a["daily_dose"], b["daily_dose"]
    if not all(d is not None and isfinite(d) and d > 0 for d in doses):
        return None
    old, new = (Decimal(str(d)) for d in doses)
    return "up" if 2 * new >= 3 * old else "down" if 2 * new <= old else "within_band"


def medication_target(view, current, covered):
    """Use the current discharge only for supervision. All citations refer to prior admissions."""
    past = [(v["visit_meta"]["hadm_id"], v["completed_visit_summary"]["tail_meds"]) for v in view["history"]]
    now = current["visit_meta"]
    if not past or view["history"][-1]["visit_meta"]["visit_idx"] != now["visit_idx"] - 1:
        return {"status": "no_released_predecessor"}
    prior, before = past[-1]
    if not covered[prior] or not covered[now["hadm_id"]]:
        return {"status": "missing_prescription_coverage"}
    after = current["completed_visit_summary"]["tail_meds"]
    result, masked, complex_classes = {}, [], []
    for drug in DRUGS:
        old = [r for r in before if r["drug_class"] == drug]
        new = [r for r in after if r["drug_class"] == drug]
        evidence = [rx_id(r) for r in old] or [f"coverage:{prior}"]
        if len(old) > 1 or len(new) > 1:
            complex_classes.append(drug)
        if old and new:
            old_set, new_set = ({r["ingredient"] for r in meds} for meds in (old, new))
            switch = len(old_set) == len(new_set) == 1 and old_set != new_set
            action = "switch" if switch else "continue"
        elif old:
            action = "stop"
        elif not new:
            action = "absent_both"
        else:
            prior_rx = [r for hid, meds in past[:-1] if covered[hid] for r in meds if r["drug_class"] == drug]
            if prior_rx:
                action = "restart"
                evidence.append(rx_id(prior_rx[-1]))
            elif len(past) == now["visit_idx"] - 1 and all(covered[hid] for hid, _ in past):
                action = "first_recorded"
                evidence.extend(f"coverage:{hid}" for hid, _ in past[:-1])
            else:
                masked.append(drug)
                action = None
        result[drug] = {"action": action, "dose_direction": dose_direction(old, new), "evidence": evidence}
    return {"status": "scored", "answer": {"medications": result}, "masked": masked,
            "complex_classes": complex_classes}


def qa_proofs(key, summaries, peak_choices):
    """Translate QA source citations into equivalent sets of agent-visible event IDs."""
    e, kind = key["evidence"], key["kind"]
    groups, scope, images = [], [], []
    if "peaks" in e:
        groups.extend(peak_choices[r["hadm_id"]] for r in e["peaks"])
    for key_name, prefix in (("past_ecg", "ecg"), ("current_ecg", "ecg"), ("current_lab", "lab"),
                             ("past_cxr", "cxr"), ("current_cxr", "cxr")):
        if key_name in e:
            ref = f"{prefix}:{e[key_name]}"
            groups.append([ref])
            if prefix == "cxr":
                images.append(ref)
    if kind == "icu_cxr":
        for r in e["pairs"]:
            groups.extend([[f"icu:{r['stay_id']}"], [f"cxr:{r['study_id']}"]])
    elif kind == "nearest":
        for r in e["history"]:
            lab, ecg = lab_id(r), f"ecg:{r['study_id']}"
            scope.extend([lab, ecg])
            if r["hadm_id"] == key["answer"]["potassium_hadm_id"]:
                groups.append([lab])
            if r["hadm_id"] == key["answer"]["qtc_hadm_id"]:
                groups.append([ecg])
    elif kind == "beta_count":
        scope = [f"coverage:{hid}" for hid in e["prescriptions_checked"]]
        for r in e["matches"]:
            groups.append([f"ecg:{r['study_id']}"])
            meds = summaries[r["hadm_id"]]["tail_meds"]
            for order in r["orders"]:
                groups.append([rx_id(m) for m in meds if order_key(m) == order])
    elif kind == "hemoglobin_claim":
        if not key["answer"]["supported"]:
            return [{"counterexample_hadm_id": r["hadm_id"],
                     "groups": [*groups, [lab_id(r)], [f"ecg:{r['study_id']}"]]}
                    for r in e["matches"] if r["hadm_id"] in key["answer"]["valid_counterexamples"]]
        scope = [lab_id(r) for r in e["first_hemoglobin"]]
        for r in e["matches"]:
            groups.extend([[lab_id(r)], [f"ecg:{r['study_id']}"]])
    return [{"groups": groups, "scope": scope, "open": images}]
