#!/usr/bin/env python3
"""Minimal ReAct / Tool-Calling pilot script for benchmark_v2 using OpenRouter.

Usage:
    1. Put OPENROUTER_API_KEY=sk-or-... in a gitignored `.env` file at the repo root
       (or export OPENROUTER_API_KEY in your shell).
    2. Run from repo root:
       /home/a1866823/.conda/envs/lang_wm/bin/python -m evaluation.pilot_openrouter_test --limit 3
"""

from __future__ import annotations

import argparse
import base64
from contextlib import closing
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from evaluation.evaluate_v2 import cases, score_case
from preprocess.benchmark_rules import DRUGS
from preprocess.qa_v2 import TEMPLATES
from preprocess.tasks_v2 import ACTIONS, COURSES, DIRECTIONS, DOSES, PHENOTYPES
from preprocess.tools_v2 import MODES, ToolSession, connect

# =============================================================================
# 1. Configuration (loads OPENROUTER_API_KEY from environment or repo-root .env)
# =============================================================================
REPO_ROOT = Path(__file__).resolve().parent.parent
# DEFAULT_MODEL = "google/gemma-4-31b-it:free"
DEFAULT_MODEL = "openrouter/free"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_BENCHMARK_DIR = Path("artifacts/benchmark_v2_pilot")
DEFAULT_DATA_DIR = Path("/home/a1866823/Project/Dataset/MIMIC-IV")


def load_api_key(env_name: str = "OPENROUTER_API_KEY") -> str:
    """Load API key from environment variable, falling back to a local .env file."""
    if value := os.environ.get(env_name, "").strip():
        return value
    for candidate in (Path(".env"), REPO_ROOT / ".env"):
        if not candidate.is_file():
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == env_name:
                val = v.strip().strip("\"'")
                if val:
                    return val
    return ""


# =============================================================================
# 2. Environment Contract (Tool Schemas & Output Schemas)
# =============================================================================
READ_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_visits",
            "description": (
                "List all released prior hospital admissions available before the current decision cutoff t_cut. "
                "Returns each prior admission's hadm_id, visit_idx, admittime, dischtime, record counts by source, "
                "prescription_coverage, and coverage citation ref ('coverage:<hadm_id>'). "
                "Note: the current ongoing admission is NOT in this list; all its pre-cutoff observations are already "
                "provided in current_input."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_records",
            "description": (
                "Run a read-only query over admissions accessible in this session (released prior admissions and the "
                "current admission's pre-cutoff snapshot) and return matching rows with their citation refs. "
                "IMPORTANT: All currently available records for the current admission are already in current_input; "
                "the current ongoing admission has NOT been discharged yet, so querying medications, diagnoses, or icu "
                "for the current hadm_id will always return an empty list (this does NOT mean prior medications were "
                "stopped). Use this tool primarily to query prior admissions.\n"
                "Available fields by source:\n"
                "- labs: hadm_id, ref, name (e.g., Creatinine, Hemoglobin, Potassium), position (first/min/max/last), "
                "value, unit, ref_low, ref_high, charttime, available_at\n"
                "- medications: hadm_id, ref, drug_class, ingredient, route, daily_dose, daily_unit, starttime "
                "(prior admissions' final-48h pre-discharge orders; also returns coverage with ref 'coverage:<hadm_id>')\n"
                "- diagnoses: hadm_id, ref, icd_code, icd_version, long_title, seq_num\n"
                "- icu: hadm_id, ref, stay_id, intime, outtime, hours, first_careunit\n"
                "- ecg: hadm_id, ref, study_id, ecg_time, artifact (bool; valid ECGs have artifact=false), "
                "hr_bpm, qtc_bazett_ms, pr_ms, qrs_ms, qt_ms\n"
                "- cxr: hadm_id, ref, study_id, charttime, view_position"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "enum": ["labs", "medications", "diagnoses", "icu", "ecg", "cxr"],
                        "description": "Data source table to query.",
                    },
                    "hadm_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Optional list of admission hadm_ids to query; omit to query all accessible admissions in this session.",
                    },
                    "filters": {
                        "type": "object",
                        "description": "Optional exact-match or list-membership filters, e.g. {\"name\": \"Creatinine\", \"position\": \"first\"} or {\"artifact\": false}.",
                    },
                    "order_by": {"type": "string", "description": "Optional field name to sort results by."},
                    "descending": {"type": "boolean", "description": "Optional; sort descending if true (default false)."},
                    "group_by": {
                        "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                        "description": "Optional field name or list of field names to group by.",
                    },
                    "aggregate": {
                        "type": "string",
                        "enum": ["count", "max", "min", "sum", "mean"],
                        "description": "Optional aggregation operator.",
                    },
                    "field": {"type": "string", "description": "Numeric field name required when aggregate is max, min, sum, or mean."},
                },
                "required": ["source"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_study",
            "description": (
                "Open a chest X-ray (cxr) image or ECG (ecg) study in this session by study_id. "
                "For CXR visual comparison questions (peak_cxr), you MUST call open_study on both the target prior "
                "CXR and the current CXR before submitting."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "study_id": {"type": "string", "description": "Study identifier string (study_id)."},
                    "modality": {"type": "string", "enum": ["cxr", "ecg"], "description": "Optional modality filter ('cxr' or 'ecg')."},
                },
                "required": ["study_id"],
            },
        },
    },
]


def case_subtype(prompt: dict) -> str:
    if prompt["task"] == "task2":
        return "medications"
    return "phenotype" if prompt["kind"] in PHENOTYPES else "cross_modal_qa"


def english_question(prompt: dict) -> str:
    """Ensure the prompt question sent to the model is always in canonical English."""
    task, kind = prompt["task"], prompt["kind"]
    if task == "task2":
        return (
            "Predict the medication regimen changes for the current admission's final 48 hours before discharge "
            "relative to the previous admission's final 48 hours before discharge. Combine prior medication history "
            "and clinical context with the current pre-cutoff clinical status to predict each of the eight medication "
            "classes' action, comparable daily dose direction (up or down for >=50% change, otherwise within_band, "
            "or null if not comparable), and pre-cutoff supporting evidence."
        )
    if kind in PHENOTYPES:
        condition = PHENOTYPES[kind]
        return (
            f"Determine the longitudinal course and recent direction for '{condition}'. "
            "Use the first measurement from each released prior admission in chronological order and the first "
            "pre-cutoff measurement from the current admission. Compare the distance beyond the reference limit "
            "between the previous and current admissions, and cite the key lab records."
        )
    if kind in TEMPLATES:
        return TEMPLATES[kind]
    return prompt["question"]


def answer_schema(task: str, kind: str) -> dict:
    """Exact JSON schema required by evaluation/evaluate_v2.py for each (task, kind)."""
    if task == "task2":
        drug_entry = {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(ACTIONS)},
                "dose_direction": {"type": ["string", "null"], "enum": [*DOSES, None]},
                "evidence": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Pre-cutoff supporting citation refs (e.g., 'rx:...' or 'coverage:...').",
                },
            },
            "required": ["action", "dose_direction", "evidence"],
            "additionalProperties": False,
        }
        return {
            "type": "object",
            "properties": {
                "medications": {
                    "type": "object",
                    "properties": {drug: drug_entry for drug in DRUGS},
                    "required": list(DRUGS),
                    "additionalProperties": False,
                }
            },
            "required": ["medications"],
            "additionalProperties": False,
        }
    if kind in PHENOTYPES:
        return {
            "type": "object",
            "properties": {
                "course": {"type": "string", "enum": list(COURSES)},
                "direction": {"type": ["string", "null"], "enum": [*DIRECTIONS, None]},
            },
            "required": ["course", "direction"],
            "additionalProperties": False,
        }
    # task1 cross-modal QA subtypes
    schemas = {
        "peak_qtc": {
            "type": "object",
            "properties": {
                "target_hadm_id": {"type": "integer"},
                "qtc": {"type": "string", "enum": ["higher", "lower", "equal"]},
            },
            "required": ["target_hadm_id", "qtc"],
            "additionalProperties": False,
        },
        "icu_cxr": {
            "type": "object",
            "properties": {
                "intervals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "hadm_id": {"type": "integer"},
                            "first": {"type": "string", "enum": ["cxr", "icu"]},
                            "seconds": {"type": "number"},
                        },
                        "required": ["hadm_id", "first", "seconds"],
                        "additionalProperties": False,
                    },
                    "minItems": 2,
                    "maxItems": 2,
                },
                "shorter_hadm_id": {"type": "integer"},
            },
            "required": ["intervals", "shorter_hadm_id"],
            "additionalProperties": False,
        },
        "nearest": {
            "type": "object",
            "properties": {
                "potassium_hadm_id": {"type": "integer"},
                "qtc_hadm_id": {"type": "integer"},
                "same_visit": {"type": "boolean"},
            },
            "required": ["potassium_hadm_id", "qtc_hadm_id", "same_visit"],
            "additionalProperties": False,
        },
        "beta_count": {
            "type": "object",
            "properties": {
                "count": {"type": "integer"},
                "lower_hr_hadm_ids": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["count", "lower_hr_hadm_ids"],
            "additionalProperties": False,
        },
        "hemoglobin_claim": {
            "type": "object",
            "properties": {
                "supported": {"type": "boolean"},
                "counterexample_hadm_id": {"type": ["integer", "null"]},
            },
            "required": ["supported", "counterexample_hadm_id"],
            "additionalProperties": False,
        },
        "peak_cxr": {
            "type": "object",
            "properties": {
                "target_hadm_id": {"type": "integer"},
                "past_effusion": {"type": "integer", "enum": [0, 1]},
                "current_effusion": {"type": "integer", "enum": [0, 1]},
            },
            "required": ["target_hadm_id", "past_effusion", "current_effusion"],
            "additionalProperties": False,
        },
    }
    return schemas[kind]


def submit_tool_schema(task: str, kind: str) -> dict:
    props = {"answer": answer_schema(task, kind)}
    required = ["answer"]
    if task != "task2":
        props["evidence"] = {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Minimal list of supporting citation refs (every ref must come from current_input or tool outputs; "
                "do not include extraneous unrelated refs)."
            ),
        }
        required.append("evidence")
    return {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final structured answer and terminate the current case after completing all required queries.",
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def validate_submission(task: str, kind: str, payload: dict) -> str | None:
    """Return an error string if payload violates the task schema, else None."""
    if not isinstance(payload, dict) or "answer" not in payload or not isinstance(payload["answer"], dict):
        return "submit_answer must contain an object 'answer' field."
    ans = payload["answer"]
    if task == "task2":
        meds = ans.get("medications")
        if not isinstance(meds, dict) or set(meds) != set(DRUGS):
            return f"answer.medications must include all eight drug classes: {list(DRUGS)}."
        for drug, val in meds.items():
            if not isinstance(val, dict):
                return f"medications.{drug} must be an object."
            if val.get("action") not in ACTIONS:
                return f"medications.{drug}.action must be one of {ACTIONS}."
            if val.get("dose_direction") not in (*DOSES, None):
                return f"medications.{drug}.dose_direction must be one of {(*DOSES, None)}."
            if not isinstance(val.get("evidence"), list) or not val["evidence"]:
                return f"medications.{drug}.evidence must be a non-empty list of citation refs."
        return None
    if not isinstance(payload.get("evidence"), list):
        return "task1 requires a list 'evidence' field."
    if kind in PHENOTYPES:
        if ans.get("course") not in COURSES:
            return f"answer.course must be one of {COURSES}."
        if ans.get("direction") not in (*DIRECTIONS, None):
            return f"answer.direction must be one of {(*DIRECTIONS, None)}."
        return None
    # task1 cross-modal QA subtypes
    if kind == "peak_qtc":
        if not (isinstance(ans.get("target_hadm_id"), int) and not isinstance(ans.get("target_hadm_id"), bool)) or ans.get("qtc") not in ("higher", "lower", "equal"):
            return "peak_qtc requires target_hadm_id (int) and qtc ('higher'|'lower'|'equal')."
    elif kind == "icu_cxr":
        intervals = ans.get("intervals")
        if not isinstance(intervals, list) or len(intervals) != 2 or not (isinstance(ans.get("shorter_hadm_id"), int) and not isinstance(ans.get("shorter_hadm_id"), bool)):
            return "icu_cxr requires exactly 2 intervals entries and shorter_hadm_id (int)."
        for item in intervals:
            if (not isinstance(item, dict) or not (isinstance(item.get("hadm_id"), int) and not isinstance(item.get("hadm_id"), bool))
                    or item.get("first") not in ("cxr", "icu")
                    or not isinstance(item.get("seconds"), (int, float))
                    or isinstance(item.get("seconds"), bool)):
                return "Each intervals item must contain hadm_id (int), first ('cxr'|'icu'), and seconds (number)."
    elif kind == "nearest":
        if (not (isinstance(ans.get("potassium_hadm_id"), int) and not isinstance(ans.get("potassium_hadm_id"), bool))
                or not (isinstance(ans.get("qtc_hadm_id"), int) and not isinstance(ans.get("qtc_hadm_id"), bool))
                or not isinstance(ans.get("same_visit"), bool)):
            return "nearest requires potassium_hadm_id (int), qtc_hadm_id (int), and same_visit (bool)."
    elif kind == "beta_count":
        if (not (isinstance(ans.get("count"), int) and not isinstance(ans.get("count"), bool))
                or not isinstance(ans.get("lower_hr_hadm_ids"), list)
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in ans["lower_hr_hadm_ids"])):
            return "beta_count requires count (int) and lower_hr_hadm_ids (list[int])."
    elif kind == "hemoglobin_claim":
        if not isinstance(ans.get("supported"), bool):
            return "hemoglobin_claim requires supported (bool)."
        ce = ans.get("counterexample_hadm_id")
        if ans["supported"] and ce is not None:
            return "counterexample_hadm_id must be null when supported is true."
        if not ans["supported"] and not (isinstance(ce, int) and not isinstance(ce, bool)):
            return "counterexample_hadm_id must be an integer hadm_id when supported is false."
    elif kind == "peak_cxr":
        if (not (isinstance(ans.get("target_hadm_id"), int) and not isinstance(ans.get("target_hadm_id"), bool))
                or ans.get("past_effusion") not in (0, 1)
                or isinstance(ans.get("past_effusion"), bool)
                or ans.get("current_effusion") not in (0, 1)
                or isinstance(ans.get("current_effusion"), bool)):
            return "peak_cxr requires target_hadm_id (int), past_effusion (0|1), and current_effusion (0|1)."
    return None


# =============================================================================
# 3. Lightweight Environment Wrapper (ClinicalEnv around ToolSession)
# =============================================================================
def _image_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG"):
        return "image/png"
    if raw.startswith(b"\xff\xd8"):
        return "image/jpeg"
    return "image/jpeg"


class ClinicalEnv:
    def __init__(self, db, data_dir: Path):
        self.db = db
        self.data_dir = data_dir
        self.session: ToolSession | None = None
        self.prompt: dict | None = None
        self.mode = "full"
        self.max_steps = 15
        self.steps = 0
        self.valid_calls: list[dict] = []
        self.full_trace: list[dict] = []
        self.submission: dict | None = None
        self.done = False

    def reset(self, prompt: dict, mode: str = "full", max_steps: int = 15) -> dict:
        self.prompt = prompt
        self.mode = mode
        self.max_steps = max_steps
        self.steps = 0
        self.valid_calls = []
        self.full_trace = []
        self.submission = None
        self.done = False
        self.session = ToolSession(self.db, prompt, self.data_dir, mode)
        return {
            "case_id": prompt["case_id"],
            "task": prompt["task"],
            "subtype": case_subtype(prompt),
            "kind": prompt["kind"],
            "subject_id": prompt["subject_id"],
            "hadm_id": prompt["hadm_id"],
            "visit_idx": prompt["visit_idx"],
            "question": english_question(prompt),
            "current_input": self.session.initial["current_input"],
            "tools": [*READ_TOOL_SCHEMAS, submit_tool_schema(prompt["task"], prompt["kind"])],
            "max_steps": max_steps,
        }

    def step(self, tool_name: str, args: dict) -> tuple[dict, list[str], bool]:
        """Execute one tool call. Returns (json_observation, image_data_urls, done)."""
        assert self.session is not None and self.prompt is not None
        self.steps += 1
        images: list[str] = []

        if tool_name == "submit_answer":
            err = validate_submission(self.prompt["task"], self.prompt["kind"], args)
            if err:
                obs = {"ok": False, "error": err, "steps_left": max(0, self.max_steps - self.steps)}
                self.full_trace.append({"step": self.steps, "tool": tool_name, "args": args, "ok": False, "error": err})
                self.done = self.steps >= self.max_steps
                return obs, images, self.done
            self.submission = {
                "case_id": self.prompt["case_id"],
                "mode": self.mode,
                "calls": list(self.valid_calls),
                "answer": args["answer"],
                "evidence": args.get("evidence", []),
            }
            self.full_trace.append({"step": self.steps, "tool": tool_name, "ok": True})
            self.done = True
            return {"ok": True, "status": "submitted"}, images, True

        if tool_name not in ("list_visits", "query_records", "open_study"):
            err = f"Unknown tool: {tool_name}"
            obs = {"ok": False, "error": err, "steps_left": max(0, self.max_steps - self.steps)}
            self.full_trace.append({"step": self.steps, "tool": tool_name, "args": args, "ok": False, "error": err})
            self.done = self.steps >= self.max_steps
            return obs, images, self.done

        clean_args = {k: v for k, v in (args or {}).items() if v is not None}
        valid_sources = ("labs", "medications", "diagnoses", "icu", "ecg", "cxr")
        if tool_name == "query_records" and clean_args.get("source") not in valid_sources:
            err = f"Invalid source {clean_args.get('source')!r}. Must be one of {valid_sources}."
            obs = {"ok": False, "error": err, "steps_left": max(0, self.max_steps - self.steps)}
            self.full_trace.append({"step": self.steps, "tool": tool_name, "args": clean_args, "ok": False, "error": err})
            self.done = self.steps >= self.max_steps
            return obs, images, self.done
        try:
            raw = self.session.call(tool_name, **clean_args)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            obs = {"ok": False, "error": err, "steps_left": max(0, self.max_steps - self.steps)}
            self.full_trace.append({"step": self.steps, "tool": tool_name, "args": clean_args, "ok": False, "error": err})
            self.done = self.steps >= self.max_steps
            return obs, images, self.done

        self.valid_calls.append({"tool": tool_name, "args": clean_args})
        if tool_name == "open_study":
            meta = {k: v for k, v in raw.items() if k not in ("images", "header", "waveform")}
            if "images" in raw:
                for img_bytes in raw["images"]:
                    mime = _image_mime(img_bytes)
                    b64 = base64.b64encode(img_bytes).decode("ascii")
                    images.append(f"data:{mime};base64,{b64}")
                meta["num_images_attached"] = len(images)
            else:
                meta["waveform_loaded"] = True
            obs = {"ok": True, "result": meta}
        else:
            obs = {"ok": True, "result": raw}
            if (tool_name == "query_records" and clean_args.get("source") in ("medications", "diagnoses", "icu")
                    and clean_args.get("hadm_ids") == [self.session.current]):
                obs["tool_hint"] = (
                    f"Admission {self.session.current} is the current ongoing admission before discharge and has no "
                    f"discharge {clean_args['source']} records yet. Query prior admissions from list_visits() instead."
                )

        self.full_trace.append({"step": self.steps, "tool": tool_name, "args": clean_args, "ok": True})
        self.done = self.steps >= self.max_steps
        return obs, images, self.done


# =============================================================================
# 4. OpenRouter API Client (stdlib urllib, automatic backoff on 429/5xx)
# =============================================================================
def call_openrouter(
    api_key: str,
    model: str,
    messages: list[dict],
    tools: list[dict],
    *,
    tool_choice: str | dict = "auto",
    temperature: float = 0.0,
    max_retries: int = 5,
    timeout: int = 120,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "temperature": temperature,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/longitudinal-medical-agent",
        "X-Title": "MIMIC-IV Longitudinal Benchmark v2 Pilot",
    }
    last_err = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(OPENROUTER_URL, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_err = f"HTTP {exc.code}: {body[:400]}"
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                wait = min(30, 2 ** attempt)
                print(f"    [retry {attempt}/{max_retries}] {last_err} -> sleep {wait}s", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(last_err) from exc
        except urllib.error.URLError as exc:
            last_err = f"URLError: {exc}"
            if attempt < max_retries:
                wait = min(20, 2 ** attempt)
                print(f"    [retry {attempt}/{max_retries}] {last_err} -> sleep {wait}s", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(last_err) from exc
    raise RuntimeError(f"OpenRouter failed after retries: {last_err}")


# =============================================================================
# 5. Minimal ReAct / Native Tool-Calling Agent Loop
# =============================================================================
SYSTEM_PROMPT = """You are a rigorous clinical longitudinal EHR reasoning assistant operating in a read-only evaluation environment.

Core Rules:
1. Current admission boundary: All records released before the decision cutoff t_cut for the current admission (hadm_id) are ALREADY provided in `current_input`. Do NOT redundantly re-query the current admission's labs/ecg/cxr, and note that the current ongoing admission has NOT been discharged yet, so it has no discharge `medications`, `diagnoses`, or `icu` rows in the database.
2. Prior history retrieval: Use `list_visits`, `query_records`, and `open_study` to inspect released prior admissions. Avoid repeating identical queries.
3. Exact minimal citations: Every ref cited in `evidence` (e.g., `lab:...`, `rx:...`, `ecg:...`, `cxr:...`, `icu:...`, `coverage:...`) must come verbatim from `current_input` or tool results. Cite ONLY the required supporting refs and do not include unrelated extras.

Task Definitions:
1. Task 1 — Longitudinal Evidence Retrieval & Reasoning (`task="task1"`):
   - Subtype `phenotype` (`Creatinine`, `Hemoglobin`, `Potassium`): Query `source="labs"` with `position="first"` across prior admissions and combine with the current first lab in `current_input`.
     * `course`: `never_observed` (all negative), `first_observed` (only current positive), `recurrent` (current positive, previous negative, earlier positive), `ongoing` (previous and current positive), `prior_only` (current negative, earlier positive).
     * `direction`: compare distance beyond the reference limit between previous and current admissions (normal value has distance 0): `worsening` / `improving` / `stable`; set `null` for `never_observed` or if potassium flips between hypokalemia and hyperkalemia.
     * `evidence`: for `never_observed` and `first_observed`, cite every admission's first lab ref (all prior + current); for `ongoing`, cite previous + current; for `recurrent` / `prior_only`, cite previous + current plus one earlier positive ref if previous was negative.
   - Subtype `cross_modal_qa` (6 cross-modal longitudinal QA kinds; always exclude invalid ECGs with `artifact=true`):
     * `peak_qtc`: find the unique prior admission with highest peak creatinine (`position="max"`), then compare current first valid ECG QTc vs that admission's last valid ECG QTc (`higher`/`lower`/`equal`). Cite EVERY prior admission's peak creatinine lab ref plus both ECG refs.
     * `icu_cxr`: find the two most recent prior admissions having both `icu` and `cxr`; compare first ICU `intime` vs first CXR `charttime` in exact seconds (`abs(cxr - icu)`). Cite both admissions' first `icu:...` and first `cxr:...` refs.
     * `nearest`: across all prior admissions with a valid ECG, query all their last potassium (`position="last"`) and last valid ECG QTc to find the closest match to current first potassium and current first valid ECG QTc. Cite current lab, current ECG, matched potassium lab, and matched ECG.
     * `beta_count`: across all prior admissions with an ECG, query `medications` (covering all those admissions) to count how many had `Beta_Blockers`, and list those whose last valid ECG `hr_bpm` is strictly lower than current first valid ECG `hr_bpm`. Cite current ECG plus each matching admission's last valid ECG and all its `Beta_Blockers` `rx:...` refs.
     * `hemoglobin_claim`: across all prior admissions with an ECG, check first hemoglobin vs `ref_low`. If any admission with `value < ref_low` has first valid ECG `hr_bpm <= current_hr`, `supported=false` and cite current ECG plus that counterexample's first Hgb lab ref and first valid ECG ref; otherwise `supported=true` and cite current ECG plus all matching admissions' first Hgb lab and first valid ECG refs.
     * `peak_cxr`: locate the highest peak creatinine prior admission, call `open_study` on both that admission's last CXR and the current first CXR to visually assess pleural effusion (`1` present / `0` absent), and cite every prior admission's peak creatinine lab ref plus both `cxr:...` refs.

2. Task 2 — Longitudinal Medication Strategy Prediction (`task="task2"`):
   - This is a PROSPECTIVE clinical prediction task at cutoff `t_cut` before current discharge. Query prior admissions' `medications` (and optionally prior `diagnoses`, `labs`, `ecg`, `cxr`) and reason jointly with `current_input` to predict what each of the eight medication classes will look like in the current admission's final 48 hours before discharge relative to the previous admission's final 48 hours.
   - Empty `medications` for the current `hadm_id` is expected (not discharged yet) and does NOT imply `stop`.
   - `action`: `continue`, `switch` (single-ingredient swap), `stop`, `absent_both`, `restart` (absent last visit, present in an earlier visit), or `first_recorded` (never recorded in any prior visit).
   - `dose_direction`: `up` (>= +50%), `down` (<= -50%), `within_band`, or `null` if not comparable single-ingredient daily doses.
   - Per-class `evidence`: cite pre-cutoff prior refs (`rx:...` when prior orders exist; `coverage:<hadm_id>` when confirming absence in prior admission(s)).

Call `submit_answer` once you have gathered the necessary evidence."""


def run_react_case(env: ClinicalEnv, prompt: dict, api_key: str, model: str, mode: str, max_steps: int) -> dict:
    obs = env.reset(prompt, mode=mode, max_steps=max_steps)
    tools = obs["tools"]
    user_payload = {
        "case_id": obs["case_id"],
        "task": obs["task"],
        "subtype": obs["subtype"],
        "kind": obs["kind"],
        "hadm_id": obs["hadm_id"],
        "visit_idx": obs["visit_idx"],
        "question": obs["question"],
        "current_input": obs["current_input"],
    }
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]

    usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
    routed_models: list[str] = []
    for turn in range(1, max_steps + 1):
        force_submit = env.steps >= max_steps - 1
        if force_submit:
            messages.append({
                "role": "user",
                "content": "Step budget is nearly exhausted. Call submit_answer now using the evidence you have collected.",
            })
        resp = call_openrouter(
            api_key,
            model,
            messages,
            [tools[-1]] if force_submit else tools,
            tool_choice="auto",
        )
        if resp.get("model"):
            routed_models.append(resp["model"])
        usage = resp.get("usage") or {}
        usage_total["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        usage_total["completion_tokens"] += int(usage.get("completion_tokens") or 0)

        msg = resp["choices"][0]["message"]
        assistant_msg: dict = {"role": "assistant", "content": msg.get("content") or ""}
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)

        if not tool_calls:
            print(f"    [turn {turn}] model replied without tool call, nudging to use tools/submit...", flush=True)
            messages.append({
                "role": "user",
                "content": "Please invoke a tool to query records or call submit_answer with your structured answer instead of replying with plain text.",
            })
            if turn >= max_steps:
                break
            continue

        for tc in tool_calls:
            fn = tc["function"]
            name = fn["name"]
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError as exc:
                parsed_args = {}
                tool_obs = {"ok": False, "error": f"Invalid JSON arguments: {exc}"}
                images, done = [], env.steps >= max_steps
            else:
                tool_obs, images, done = env.step(name, parsed_args)

            summary_arg = json.dumps(parsed_args, ensure_ascii=False)
            if len(summary_arg) > 120:
                summary_arg = summary_arg[:120] + "..."
            print(f"    [step {env.steps}] {name}({summary_arg}) -> ok={tool_obs.get('ok')}", flush=True)

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(tool_obs, ensure_ascii=False),
            })
            if images:
                content_blocks = [{"type": "text", "text": f"Chest X-ray image(s) returned by open_study(study_id={parsed_args.get('study_id')}):"}]
                for url in images:
                    content_blocks.append({"type": "image_url", "image_url": {"url": url}})
                messages.append({"role": "user", "content": content_blocks})
            if done:
                break
        if env.done:
            break

    return {
        "submission": env.submission,
        "trace": env.full_trace,
        "usage": usage_total,
        "routed_models": sorted(set(routed_models)),
    }


# =============================================================================
# 6. Case Selection & CLI Entrypoint
# =============================================================================
def select_cases(all_pairs: list[tuple[dict, dict]], task: str, subtype: str, kind: str | None, limit: int):
    filtered = [
        (p, k) for p, k in all_pairs
        if (task == "all" or p["task"] == task)
        and (subtype == "all" or case_subtype(p) == subtype)
        and (kind is None or p["kind"] == kind)
    ]
    if limit <= 0 or limit >= len(filtered):
        return filtered
    if kind is None and subtype == "all":
        order = ("phenotype", "medications", "cross_modal_qa") if task == "all" else (
            ("phenotype", "cross_modal_qa") if task == "task1" else ("medications",)
        )
        buckets = {s: [(p, k) for p, k in filtered if case_subtype(p) == s] for s in order}
        picked, idx = [], 0
        while len(picked) < limit:
            added = False
            for s in order:
                if idx < len(buckets[s]) and len(picked) < limit:
                    picked.append(buckets[s][idx])
                    added = True
            if not added:
                break
            idx += 1
        return picked
    return filtered[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark_dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="test")
    parser.add_argument("--mode", choices=MODES, default="full")
    parser.add_argument(
        "--task",
        choices=("all", "task1", "task2"),
        default="all",
        help="Task filter: task1 (evidence retrieval & longitudinal reasoning) or task2 (medication prediction).",
    )
    parser.add_argument(
        "--subtype",
        choices=("all", "phenotype", "cross_modal_qa", "medications"),
        default="all",
        help="Optional subtype filter within task1/task2.",
    )
    parser.add_argument("--kind", default=None, help="Optional kind filter, e.g., Creatinine / peak_qtc / medications.")
    parser.add_argument("--limit", type=int, default=3, help="Number of cases to run (0 = all matching cases).")
    parser.add_argument("--max_steps", type=int, default=15)
    parser.add_argument("--out", type=Path, default=Path("artifacts/openrouter_pilot_preds.jsonl"))
    parser.add_argument("--trace_out", type=Path, default=Path("artifacts/openrouter_pilot_traces.jsonl"))
    parser.add_argument("--sleep", type=float, default=2.0, help="Seconds to pause between cases to avoid free-tier rate limits.")
    args = parser.parse_args()

    api_key = load_api_key("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("Please set OPENROUTER_API_KEY in a local .env file or via the OPENROUTER_API_KEY environment variable.")

    all_pairs = list(cases(args.benchmark_dir, args.split))
    selected = select_cases(all_pairs, args.task, args.subtype, args.kind, args.limit)
    if not selected:
        raise SystemExit("No matching cases found. Check --split / --task / --subtype / --kind.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.trace_out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Model: {args.model} | Split: {args.split} | Mode: {args.mode} | Cases: {len(selected)}", flush=True)
    scores = []
    with (
        closing(connect(args.benchmark_dir)) as db,
        args.out.open("w", encoding="utf-8") as pred_f,
        args.trace_out.open("w", encoding="utf-8") as trace_f,
    ):
        env = ClinicalEnv(db, args.data_dir)
        for i, (prompt, key) in enumerate(selected, 1):
            sub_name = case_subtype(prompt)
            print(f"\n[{i}/{len(selected)}] {prompt['case_id']} ({prompt['task']}/{sub_name}/{prompt['kind']})", flush=True)
            t0 = time.time()
            outcome = run_react_case(env, prompt, api_key, args.model, args.mode, args.max_steps)
            dt = time.time() - t0
            sub = outcome["submission"]

            score = None
            if sub is not None:
                pred_f.write(json.dumps(sub, ensure_ascii=False) + "\n")
                pred_f.flush()
                verify_session = ToolSession(db, prompt, args.data_dir, args.mode)
                score = score_case(key, sub, verify_session)
                scores.append(score)
                print(
                    f"  => DONE in {dt:.1f}s | routed={outcome['routed_models']} | calls={score['calls']} | "
                    f"answer={score['answer']} | joint={score['joint']} | "
                    f"evidence_f1={score.get('evidence_f1')} | tokens={outcome['usage']}",
                    flush=True,
                )
            else:
                print(f"  => FAILED (no valid submission in {args.max_steps} steps, {dt:.1f}s)", flush=True)

            trace_row = {
                "case_id": prompt["case_id"],
                "task": prompt["task"],
                "subtype": sub_name,
                "model": args.model,
                "routed_models": outcome["routed_models"],
                "mode": args.mode,
                "elapsed_sec": round(dt, 2),
                "usage": outcome["usage"],
                "submission": sub,
                "ground_truth_answer": key["answer"],
                "score": score,
                "trace": outcome["trace"],
            }
            trace_f.write(json.dumps(trace_row, ensure_ascii=False) + "\n")
            trace_f.flush()

            if i < len(selected) and args.sleep > 0:
                time.sleep(args.sleep)

    print("\n=== Pilot Summary ===")
    print(f"Submitted: {len(scores)}/{len(selected)}")
    if scores:
        mean_ans = sum(float(s["answer"]) for s in scores) / len(scores)
        mean_joint = sum(float(s["joint"]) for s in scores) / len(scores)
        mean_calls = sum(s["calls"] for s in scores) / len(scores)
        print(f"Mean answer: {mean_ans:.3f} | Mean joint: {mean_joint:.3f} | Mean calls: {mean_calls:.2f}")
    print(f"Predictions saved to: {args.out}")
    print(f"Traces saved to:      {args.trace_out}")


if __name__ == "__main__":
    main()
