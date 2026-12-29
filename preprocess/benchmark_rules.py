"""Deterministic label rules and the visit-level model input projection."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
import math
import re
from statistics import mean


T1_MASKS = {
    "icu_escalation": "t1_icu",
    "critical_intervention": "t1_intervention",
    "readmission_30d": "t1_readmission",
    "organ_decompensation": "t1_organ",
}
QA_CLASSES = ("Acute_Worsening", "Chronic_Stable", "Improving_Resolving")
ACTION_CLASSES = ("Initiate", "Hold_or_Stop", "Dose_Adjust", "Continue")
QA_LABS = ("Creatinine", "Potassium", "Hemoglobin")
ECG_ARTIFACT = re.compile(r"\b(?:lead reversal|reversed (?:limb )?leads?|limb leads? reversed)\b", re.I)
PRESSOR_WORDS = re.compile(r"\b(?:noradrenaline|norepinephrine|epinephrine|adrenaline|vasopressin|"
                           r"dopamine|phenylephrine|levophed|neosynephrine|dobutamine)\b", re.I)
CLUE_BLOCKLIST = re.compile(r"\b(?:intubat\w*|extubat\w*|endotracheal|ett|ventilat\w*|vasopress\w*|"
                             r"icu|arrest|post[- ]?op\w*|after|interval|improv\w*|worsen\w*|"
                             r"line (?:check|position)|new|discharg\w*|expir\w*)\b", re.I)
SYMPTOMS = {
    "dyspnea": r"\b(?:dyspn[oe]a|shortness of breath|sob)\b",
    "chest pain": r"\bchest pain\b",
    "cough": r"\bcough\b",
    "fever": r"\bfever\b",
    "hypoxia": r"\bhypoxi[ac]\b",
}

# Unified ICD-9-CM / ICD-10-CM prefixes when an AHRQ crosswalk is unavailable.
DX_PREFIXES = {
    "Heart Failure": (("428", "40201", "40211", "40291", "40401", "40403", "40411", "40413", "40491", "40493"),
                      ("I50", "I110", "I130", "I132")),
    "CKD": (("585", "403", "404"), ("N18", "I12", "I13")),
    "AKI": (("584",), ("N17",)),
    "COPD": (("491", "492", "496"), ("J41", "J42", "J43", "J44")),
    "Asthma": (("493",), ("J45", "J46")),
    "Infection-Sepsis": (("038", "99591", "99592", "78552"), ("A40", "A41", "R652")),
    "Pneumonia": (("480", "481", "482", "483", "484", "485", "486", "5070"), ("J12", "J13", "J14", "J15", "J16", "J17", "J18", "J690")),
    "CAD": (("410", "411", "412", "413", "414"), ("I20", "I21", "I22", "I24", "I25")),
    "Arrhythmia": (("4270", "4271", "4272", "4273", "4274", "4276", "4278", "4279"), ("I47", "I48", "I49")),
    "Respiratory Failure": (("51881", "51883", "51884"), ("J96",)),
    "Hypertension": (("401", "402", "403", "404", "405"), ("I10", "I11", "I12", "I13", "I15", "I16")),
    "Diabetes": (("249", "250"), ("E08", "E09", "E10", "E11", "E13")),
    "Electrolyte Disorders": (("276",), ("E87",)),
    "Shock": (("7855",), ("R57",)),
    "Stroke/TIA": (("430", "431", "432", "433", "434", "435", "436"), ("I60", "I61", "I62", "I63", "I64", "G45")),
    "Venous Thromboembolism": (("4151", "451", "453"), ("I26", "I80", "I82")),
    "Urinary Infection": (("590", "5950", "5990"), ("N10", "N12", "N300", "N390")),
    "Anemia": (("280", "281", "282", "283", "284", "285"), ("D50", "D51", "D52", "D53", "D55", "D56", "D57", "D58", "D59", "D60", "D61", "D62", "D63", "D64")),
    "Liver Disease": (("570", "571", "5722", "5723", "5724"), ("K70", "K72", "K73", "K74", "K76")),
}
STRATA = ("Heart Failure", "CKD", "COPD", "Infection-Sepsis", "CAD")
ACUTE_PREFIXES = {
    "Heart Failure": (("42821", "42823", "42831", "42833", "42841", "42843"),
                      ("I5021", "I5023", "I5031", "I5033", "I5041", "I5043")),
    "AKI": DX_PREFIXES["AKI"],
    "COPD": (("49121", "49122"), ("J440", "J441")),
    "CAD": (("410",), ("I21", "I22")),
    "Respiratory Failure": (("51881", "51884"), ("J960", "J962")),
    "Infection-Sepsis": DX_PREFIXES["Infection-Sepsis"],
}
CCSR_NAMES = {
    "heart failure": "Heart Failure", "chronic kidney disease": "CKD",
    "acute and unspecified renal failure": "AKI", "chronic obstructive pulmonary disease and bronchiectasis": "COPD",
    "asthma": "Asthma", "septicemia": "Infection-Sepsis", "pneumonia": "Pneumonia",
    "acute myocardial infarction": "CAD", "coronary atherosclerosis and other heart disease": "CAD",
    "cardiac dysrhythmias": "Arrhythmia", "respiratory failure; insufficiency; arrest": "Respiratory Failure",
    "essential hypertension": "Hypertension", "hypertension with complications and secondary hypertension": "Hypertension",
    "diabetes mellitus with complication": "Diabetes", "diabetes mellitus without complication": "Diabetes",
    "fluid and electrolyte disorders": "Electrolyte Disorders", "shock": "Shock",
    "cerebral infarction": "Stroke/TIA", "transient cerebral ischemia": "Stroke/TIA",
    "pulmonary embolism": "Venous Thromboembolism", "urinary tract infections": "Urinary Infection",
    "deficiency and other anemia": "Anemia", "diseases of liver": "Liver Disease",
}

DRUGS = {
    "Loop_Diuretics": "furosemide torsemide bumetanide etacrynic",
    "Beta_Blockers": "metoprolol carvedilol bisoprolol atenolol labetalol propranolol nadolol nebivolol sotalol",
    "ACEi_ARB": "lisinopril enalapril ramipril captopril benazepril quinapril fosinopril perindopril trandolapril "
                "losartan valsartan candesartan irbesartan olmesartan telmisartan azilsartan eprosartan sacubitril",
    "Antiplatelets": "aspirin clopidogrel ticagrelor prasugrel dipyridamole cilostazol ticlopidine",
    "Anticoagulants": "warfarin apixaban rivaroxaban dabigatran edoxaban enoxaparin dalteparin fondaparinux heparin",
    "Metformin": "metformin", "Insulin": "insulin",
    "CCB": "amlodipine nifedipine diltiazem verapamil felodipine isradipine nicardipine nimodipine",
}
DRUG_ALIASES = {
    "lasix": "furosemide", "demadex": "torsemide", "bumex": "bumetanide", "toprol": "metoprolol",
    "lopressor": "metoprolol", "coreg": "carvedilol", "zestril": "lisinopril", "cozaar": "losartan",
    "entresto": "sacubitril", "plavix": "clopidogrel", "asa": "aspirin", "brilinta": "ticagrelor",
    "coumadin": "warfarin", "eliquis": "apixaban", "xarelto": "rivaroxaban", "lovenox": "enoxaparin",
    "glucophage": "metformin", "norvasc": "amlodipine", "cardizem": "diltiazem", "lantus": "insulin",
    "humalog": "insulin", "novolog": "insulin", "levemir": "insulin", "tresiba": "insulin",
}
DRUG_CLASS = {drug: category for category, names in DRUGS.items() for drug in names.split()}
MED_MATCH = re.compile(r"\b(?:" + "|".join([*DRUG_CLASS, *DRUG_ALIASES]) + r")\b", re.I)
REGIMEN_TYPES = re.compile(r"\b(?:prn\w*|as needed|sliding scale|flush|stat|on[- ]?call|x1)\b", re.I)
FREQUENCY = {"DAILY": 1, "ONCEDAILY": 1, "QD": 1, "QDAY": 1, "QAM": 1, "QPM": 1, "QHS": 1, "HS": 1,
             "BID": 2, "TID": 3, "QID": 4, "AC": 3, "ACHS": 4, "QOD": 0.5, "WEEKLY": 1 / 7}
ROUTE_ALIASES = {"ORAL": "PO", "NGT": "NG", "G TUBE": "PEG", "SQ": "SC", "TRANSDERMAL": "TD"}
INSULIN_TYPES = {"glargine": ("glargine", "lantus", "basaglar"), "lispro": ("lispro", "humalog"),
                 "aspart": ("aspart", "novolog"), "detemir": ("detemir", "levemir"),
                 "degludec": ("degludec", "tresiba"), "nph": ("nph", "isophane"), "regular": ("regular",)}


def timestamp(value):
    return datetime.fromisoformat(value) if isinstance(value, str) else value


def number(value):
    if value is not None and re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", str(value).strip()):
        result = float(value)
        return result if math.isfinite(result) else None
    return None


def icd_labels(codes, ccsr):
    categories, acute = set(), set()
    for row in codes:
        code = row["icd_code"].upper().replace(".", "")
        version = {9: 0, 10: 1}[row["icd_version"]]
        matches = {category for category, prefixes in DX_PREFIXES.items() if code.startswith(prefixes[version])}
        categories.update(ccsr.get(code, matches) if version == 1 else matches)
        acute.update(category for category, prefixes in ACUTE_PREFIXES.items() if code.startswith(prefixes[version]))
    return categories | acute, acute


def freq_per_day(value):
    freq = value.upper().replace(" ", "")
    if freq in FREQUENCY:
        return FREQUENCY[freq]
    hours = re.fullmatch(r"Q(\d+)H(?:R|RS)?", freq)
    return 24 / int(hours[1]) if hours and int(hours[1]) else None


def tail_meds(orders, pharmacy, hadm_id, admit, discharge):
    medications = {}
    for order in orders:
        drug = order["drug"].strip().lower()
        start = timestamp(order["starttime"] or None)
        stop = timestamp(order["stoptime"] or None)
        if start is None or start > discharge or order["drug_type"] == "BASE":
            continue
        if stop and stop < max(admit, discharge - timedelta(hours=48)):
            continue
        match = MED_MATCH.search(drug)
        route = order["route"].upper().strip()
        if match is None or not re.fullmatch(r"PO(?:\W.*)?|ORAL|NGT?|PEG|G TUBE|J TUBE|SC|SQ|SUBCUT\w*|TD|TRANSDERMAL", route):
            continue
        details = pharmacy.get(order["pharmacy_id"], {})
        freq = details.get("frequency", "")
        if REGIMEN_TYPES.search(f"{drug} {freq}") or freq.strip().upper() == "ONCE" or PRESSOR_WORDS.search(drug):
            continue
        ingredient = DRUG_ALIASES.get(match[0], match[0])
        category = DRUG_CLASS[ingredient]
        if ingredient == "insulin":
            insulin = next((kind for kind, aliases in INSULIN_TYPES.items() if any(a in drug for a in aliases)), "unspecified")
            ingredient = f"insulin {insulin}"
        if ingredient == "metoprolol":
            if re.search(r"succinate|toprol|\bxl\b", drug):
                ingredient += " succinate"
            elif re.search(r"tartrate|lopressor", drug):
                ingredient += " tartrate"
        dose, unit = number(order["dose_val_rx"]), order["dose_unit_rx"].strip().lower()
        if (ingredient == "heparin" and (dose is None or dose <= 7500)) or (
            ingredient == "enoxaparin" and dose in {30, 40} and unit == "mg"
        ):
            continue
        per_day = number(order["doses_per_24_hrs"]) or number(details.get("doses_per_24_hrs")) or freq_per_day(freq)
        units = {"mg": ("mg", 1), "mcg": ("mg", 0.001), "ug": ("mg", 0.001), "gm": ("mg", 1000),
                 "g": ("mg", 1000), "unit": ("units", 1), "units": ("units", 1), "iu": ("units", 1)}
        standard, factor = units.get(unit, (None, None))
        if route.startswith("SUBCUT"):
            route = "SC"
        med = {
            "hadm_id": hadm_id, "drug_class": category, "ingredient": ingredient, "starttime": start,
            "route": ROUTE_ALIASES.get(route, route),
            "dose": dose, "dose_unit": unit or None, "doses_per_24_hrs": per_day,
            "daily_dose": round(dose * factor * per_day, 6) if dose and dose > 0 and factor and per_day and per_day > 0 else None,
            "daily_unit": standard,
        }
        key = ingredient, med["route"]
        if key not in medications or start > medications[key]["starttime"]:
            medications[key] = med
        elif start == medications[key]["starttime"] and med["daily_dose"] != medications[key]["daily_dose"]:
            medications[key]["daily_dose"] = None
    return sorted(medications.values(), key=lambda med: (med["drug_class"], med["ingredient"], med["route"]))


def medication_actions(previous, current):
    def by_class(meds):
        grouped = defaultdict(dict)
        for med in meds:
            grouped[med["drug_class"]][med["ingredient"], med["route"]] = med
        return grouped

    before, after = by_class(previous), by_class(current)
    actions, evidence = {}, {}
    for category in sorted(before.keys() | after.keys()):
        old, new = before[category], after[category]
        normalized = []
        for key in sorted(old.keys() & new.keys()):
            previous_dose, current_dose = old[key]["daily_dose"], new[key]["daily_dose"]
            if previous_dose and current_dose and old[key]["daily_unit"] == new[key]["daily_unit"]:
                normalized.append({"ingredient": key[0], "route": key[1], "relative_change": round(current_dose / previous_dose - 1, 8)})
        old_ingredients, new_ingredients = {key[0] for key in old}, {key[0] for key in new}
        if not old:
            action = "Initiate"
        elif not new:
            action = "Hold_or_Stop"
        elif any(abs(row["relative_change"]) >= 0.5 for row in normalized):
            action = "Dose_Adjust"
        else:
            action = "Continue"
        actions[category] = action
        evidence[category] = {
            "prior": list(old.values()), "current": list(new.values()), "comparable_doses": normalized,
            "ingredient_switch": bool(old_ingredients - new_ingredients and new_ingredients - old_ingredients),
        }
    return actions, evidence


def observation_window(admit):
    return admit - timedelta(hours=24)


def decision_time(admit, icu_times, interventions):
    """Set the shared retrospective cutoff 30 minutes before the earliest anchor."""
    return min([admit + timedelta(hours=6), *icu_times, *(event["starttime"] for event in interventions)]) - timedelta(minutes=30)


def released_history(visits, cutoff):
    return [visit for visit in visits if timestamp(visit["completed_visit_summary"]["available_after"]) <= cutoff]


def visible_cxr(study, cutoff):
    keys = ("study_id", "charttime", "view_position", "image_paths")
    if study.get("report_available_at") and timestamp(study["report_available_at"]) <= cutoff:
        keys += ("report_available_at", "cxr_report", "chexpert")
    return {key: study[key] for key in keys}


def has_ecg_artifact(ecg):
    return any(ECG_ARTIFACT.search(ecg.get(f"report_{i}") or "") for i in range(18))


def snapshot(patient, visit_idx, *, include_qa=True):
    """Project a full patient timeline onto the evidence available at one visit's cutoff."""
    current = patient["visits"][visit_idx - 1]
    cutoff = timestamp(current["visit_meta"]["t_cut"])
    history = []
    for visit in released_history(patient["visits"][:visit_idx - 1], cutoff):
        summary = visit["completed_visit_summary"]
        day = timestamp(summary["available_after"]).date()
        history.append({"visit_meta": visit["visit_meta"], "completed_visit_summary": {
            **summary, "cxr": [visible_cxr(record, cutoff) for record in summary["cxr"]],
            "procedures": [record for record in summary["procedures"] if not record["chartdate"]
                           or timestamp(record["chartdate"]).date() <= day],
        }})
    outside = patient["outpatient_records"]
    outpatient = {
        "cxr": [visible_cxr(record, cutoff) for record in outside["cxr"] if timestamp(record["charttime"]) <= cutoff],
        "ecg": [record for record in outside["ecg"] if timestamp(record["ecg_time"]) <= cutoff],
    }
    view = {"patient_meta": {key: patient["patient_meta"][key] for key in ("subject_id", "gender", "anchor_age")},
            "outpatient_records": outpatient, "history": history,
            "visit_meta": {key: current["visit_meta"][key] for key in ("visit_idx", "hadm_id", "is_index_visit")},
            "current_input": current["current_input"]}
    if include_qa:
        view["qa_questions"] = qa_questions(view)
    else:
        view["current_input"] = {k: v for k, v in current["current_input"].items() if k != "prior_tail_meds"}
    return view


def histories(view, modality, time_field, before):
    records = list(view["outpatient_records"][modality])
    for visit in view["history"]:
        records.extend(visit["completed_visit_summary"][modality])
    return sorted((row for row in records if timestamp(row[time_field]) < before),
                  key=lambda row: timestamp(row[time_field]))


def qa_questions(view):
    current, past = view["current_input"], view["history"]
    last = past[-1]["completed_visit_summary"]["lab_trajectories"] if past else {}
    hid = view["visit_meta"]["hadm_id"]
    questions = []
    for lab in current["labs"]:
        key = lab["name"]
        if key in QA_LABS and key in last and last[key]["last"]["unit"] == lab["unit"]:
            questions.append({"qa_id": f"{hid}:lab:{key}", "modality": "Lab", "target_entity": key,
                              "question": f"How has {key} changed relative to the previous discharge and earlier measurements?"})
    if current["cxr"] and histories(view, "cxr", "charttime", timestamp(current["cxr"][0]["charttime"])):
        questions.append({"qa_id": f"{hid}:cxr", "modality": "CXR", "target_entity": "Radiographic changes",
                          "question": "What is the direction of change on the current chest radiograph relative to prior studies?"})
    if current["ecg"] and histories(view, "ecg", "ecg_time", timestamp(current["ecg"][0]["ecg_time"])):
        questions.append({"qa_id": f"{hid}:ecg", "modality": "ECG", "target_entity": "Heart rate and QTc",
                          "question": "How do heart rate and QTc on the current ECG compare with this patient's previous ECGs?"})
    return questions


def lab_qa(view, name):
    lab = next(row for row in view["current_input"]["labs"] if row["name"] == name)
    trajectories = [v["completed_visit_summary"]["lab_trajectories"].get(name) for v in view["history"]]
    previous = trajectories[-1]["last"]
    values = [trajectory["last"]["value"] for trajectory in trajectories
              if trajectory and trajectory["last"]["unit"] == lab["unit"]]
    current, last, baseline = lab["value"], previous["value"], mean(values)
    change = round(current - last, 6)
    low, high = lab["ref_low"], lab["ref_high"]
    label = None
    if name == "Creatinine":
        if change >= 0.3 or (last > 0 and current >= round(1.5 * last, 6)):
            label = "Acute_Worsening"
        elif change <= -0.3:
            label = "Improving_Resolving"
        elif max(abs(change), abs(current - baseline)) <= 0.2 + 1e-8 and high and min(current, last, baseline) > high:
            label = "Chronic_Stable"
    elif name == "Potassium":
        low, high = low or 3.5, high or 5.0
        distance = lambda v: max(low - v, v - high, 0)
        delta = round(distance(current) - distance(last), 6)
        if delta >= 0.5:
            label = "Acute_Worsening"
        elif delta <= -0.5:
            label = "Improving_Resolving"
        elif (max(current, last, baseline) < low or min(current, last, baseline) > high) and max(abs(change), abs(current - baseline)) <= 0.2 + 1e-8:
            label = "Chronic_Stable"
    elif low:
        if current < low and change <= -1:
            label = "Acute_Worsening"
        elif last < low and change >= 1:
            label = "Improving_Resolving"
        elif max(current, last, baseline) < low and max(abs(change), abs(current - baseline)) <= 0.5:
            label = "Chronic_Stable"
    return label, {"current": lab, "prior_discharge": previous, "historical_mean": round(baseline, 4),
                   "historical_visits": len(values), "delta": change}


CXR_CHANGE = {
    "Improving_Resolving": re.compile(r"\b(?:interval\s+resolution|resolv(?:ed|ing)|resolution|improv(?:ed|ing|ement)|decreas(?:ed|ing|e))\b", re.I),
    "Chronic_Stable": re.compile(r"\b(?:unchanged|stable|no\s+(?:(?:significant|definite|appreciable|substantial|interval)\s+)*change)\b", re.I),
    "Acute_Worsening": re.compile(r"\b(?:new(?:ly)?|worsen(?:ed|ing)|increas(?:ed|ing|e)|progress(?:ed|ive|ion))\b", re.I),
}
CXR_ENTITY = re.compile(r"\b(?:opacit(?:y|ies)|infiltrates?|atelectasis|(?:pleural\s+)?effusions?|edema|"
                        r"consolidation|pneumonia|pneumothorax|vascular congestion|cardiomegaly|"
                        r"(?:cardiac|cardiomediastinal) (?:silhouette|size)|interstitial markings)\b", re.I)
CXR_AMBIGUOUS = re.compile(r"\b(?:may|might|possible|possibly|questionable|cannot exclude|could|likely)\b", re.I)
CXR_NO_COMPARISON = re.compile(r"\b(?:none|no (?:previous|prior|comparison)|unavailable|not available)\b", re.I)
CXR_RELATIVE = re.compile(r"\b(?:interval|prior|previous\w*|compared|relative to|since)\b", re.I)


def cxr_qa(study, past_studies):
    report = study["cxr_report"]
    if not report:
        return None, {}
    evidence = defaultdict(set)
    comparison = report["comparison"]
    has_comparison = bool(comparison and not CXR_NO_COMPARISON.search(comparison))
    body = " ".join(section for section in (report["impression"], report["findings"]) if section)
    for clause in re.split(r"[.;]|\b(?:but|however|whereas)\b", body, flags=re.I):
        clause = clause.strip()
        if CXR_AMBIGUOUS.search(clause):
            continue
        entities = list(CXR_ENTITY.finditer(clause))
        for label, pattern in CXR_CHANGE.items():
            for change in pattern.finditer(clause):
                before = clause[max(0, change.start() - 30):change.start()]
                if re.search(r"\b(?:no|not|without|neither|no evidence of)\s+(?:(?:significant|definite|interval|new)\s+)*$", before, re.I):
                    continue
                if change[0].lower().startswith(("increas", "decreas")) and not (has_comparison or CXR_RELATIVE.search(clause)):
                    continue
                close_entity = any(max(change.start() - e.end(), e.start() - change.end()) <= 45 for e in entities)
                explicit_global = change[0].lower().startswith("no ") and (
                    re.fullmatch(r"no (?:(?:significant|definite|appreciable|substantial|interval) )*change", clause, re.I)
                    or re.search(r"\b(?:prior|previous|comparison)\b", clause, re.I)
                )
                if close_entity or explicit_global:
                    evidence[label].add(clause)
    if len(evidence) != 1:
        return None, {}
    label = next(iter(evidence))
    return label, {"current_study_id": study["study_id"], "current_charttime": study["charttime"],
                   "prior_study_ids": [row["study_id"] for row in past_studies], "comparison": report["comparison"],
                   "matched_statements": sorted(evidence[label])}


def ecg_qa(ecg, history):
    measures = ("hr_bpm", "qtc_bazett_ms")
    clean = [row for row in history if not has_ecg_artifact(row)]
    values = {key: [row["intervals"][key] for row in clean if row["intervals"][key] is not None] for key in measures}
    average = {key: mean(values[key]) if values[key] else None for key in measures}
    evidence = {"current_study_id": ecg["study_id"], "current_ecg_time": ecg["ecg_time"],
                "current": ecg["intervals"], "historical_mean": average,
                "historical_counts": {key: len(values[key]) for key in measures}}
    if has_ecg_artifact(ecg):
        evidence["artifact_statements"] = [value for key, value in ecg.items() if key.startswith("report_")
                                           and value and ECG_ARTIFACT.search(value)]
        return "Artifact_Alert", evidence
    label = None
    for key, upper in zip(measures, (100, 470)):
        now, prior = ecg["intervals"][key], average[key]
        if now is None or prior is None or now <= upper:
            continue
        delta = (now - prior) / prior if key == "hr_bpm" else now - prior
        if delta > (0.4 if key == "hr_bpm" else 30):
            return "Acute_Worsening", evidence
        if prior > upper and abs(delta) <= (0.2 if key == "hr_bpm" else 30):
            label = "Chronic_Stable"
    return label, evidence


def qa_truth(view, report_study):
    truth = []
    for question in view["qa_questions"]:
        modality = question["modality"]
        if modality == "Lab":
            label, evidence = lab_qa(view, question["target_entity"])
        elif modality == "CXR":
            earlier = histories(view, "cxr", "charttime", report_study["charttime"])
            label, evidence = cxr_qa(report_study, earlier)
        else:
            current = view["current_input"]["ecg"][0]
            label, evidence = ecg_qa(current, histories(view, "ecg", "ecg_time", timestamp(current["ecg_time"])))
        if label:
            truth.append({**question, "label": label, "objective_evidence": evidence, "scored": label in QA_CLASSES})
    return truth
