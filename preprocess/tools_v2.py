"""Read-only tool sessions for a fixed patient, decision point and history depth."""

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sqlite3

from .benchmark_rules import has_ecg_artifact
from .tasks_v2 import lab_id, rx_id


MODES = ("current", "last", "full")
TOOLS = ("list_visits", "query_records", "open_study")
SCHEMA = """
CREATE TABLE windows(subject INTEGER, admission INTEGER, history TEXT, PRIMARY KEY(subject, admission));
CREATE TABLE records(subject INTEGER, admission INTEGER, phase TEXT, payload TEXT,
                     PRIMARY KEY(subject, admission, phase));
"""


def project(hid, data, *, meta=None, covered=False, duplicate_peaks=()):
    """Only structured fields needed by tools cross the projection boundary."""
    rows, media = [], {}

    def add(source, ref, **fields):
        rows.append(dict(source=source, ref=ref, hadm_id=hid, **fields))

    if meta:
        for series in data["lab_trajectories"].values():
            for position in ("first", "min", "max", "last"):
                row = series[position]
                add("labs", lab_id(row), position=position, **row)
        for row in duplicate_peaks:
            add("labs", lab_id(row), position="max", **row)
        for row in data["tail_meds"]:
            add("medications", rx_id(row), **{k: v for k, v in row.items() if k != "hadm_id"})
        for i, row in enumerate(data["diagnoses"]):
            add("diagnoses", f"dx:{hid}:{i}", **row)
        for row in data["icu"]:
            add("icu", f"icu:{row['stay_id']}", **row)
    else:
        for row in data["labs"]:
            add("labs", lab_id(row), position="first", **row)
    for row in data["ecg"]:
        sid = str(row["study_id"])
        add("ecg", f"ecg:{sid}", study_id=sid, ecg_time=row["ecg_time"],
            artifact=has_ecg_artifact(row), **row["intervals"])
        media[f"ecg:{sid}"] = row["waveform_path"]
    for row in data["cxr"]:
        sid = str(row["study_id"])
        add("cxr", f"cxr:{sid}", study_id=sid, charttime=row["charttime"], view_position=row["view_position"])
        media[f"cxr:{sid}"] = row["image_paths"]
    block = {"rows": rows, "media": media}
    if meta:
        block["visit"] = {"hadm_id": hid, "visit_idx": meta["visit_idx"], "admittime": meta["admittime"],
                          "dischtime": data["available_after"], "counts": dict(Counter(r["source"] for r in rows)),
                          "prescription_coverage": covered, "ref": f"coverage:{hid}"}
    return block


def connect(directory):
    path = (Path(directory) / "server.sqlite").resolve()
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


class ToolSession:
    """Create on the server. Expose only the three operations through call()."""

    def __init__(self, db, prompt, root, mode="full"):
        self.root = Path(root)
        self.mode = mode
        sid, hid = prompt["subject_id"], prompt["hadm_id"]
        history, = db.execute("SELECT history FROM windows WHERE subject=? AND admission=?", (sid, hid)).fetchone()
        ids = json.loads(history)
        self.history = {"current": [], "last": ids[-1:], "full": ids}[mode]
        self.current = hid
        self.blocks = {}
        for admission in [*self.history, hid]:
            phase = "current" if admission == hid else "past"
            payload, = db.execute("SELECT payload FROM records WHERE subject=? AND admission=? AND phase=?",
                                  (sid, admission, phase)).fetchone()
            self.blocks[admission] = json.loads(payload)
        self.trace, self.opened = [], set()
        self.visible = {r["ref"] for r in self.blocks[hid]["rows"]}
        self.initial = {**prompt, "current_input": deepcopy(self.blocks[hid]["rows"]), "tools": list(TOOLS)}

    def _log(self, tool, args, refs, visits, missing=()):
        ids = sorted(set(refs))
        self.visible.update(ids)
        self.trace.append({"tool": tool, "args": args, "event_ids": ids,
                           "visits": visits, "missing": list(missing)})

    def list_visits(self):
        rows = [self.blocks[hid]["visit"] for hid in self.history]
        self._log("list_visits", {}, [r["ref"] for r in rows], self.history,
                  [r["hadm_id"] for r in rows if not r["prescription_coverage"]])
        return deepcopy(rows)

    def query_records(self, source, hadm_ids=None, filters=None, order_by=None, descending=False,
                      group_by=None, aggregate=None, field=None):
        """Filter by equality or membership. Aggregates retain contributing event IDs."""
        args = {"source": source, "hadm_ids": hadm_ids, "filters": filters, "order_by": order_by,
                "descending": descending, "group_by": group_by, "aggregate": aggregate, "field": field}
        requested = set(self.blocks if hadm_ids is None else hadm_ids)
        if not requested <= self.blocks.keys():
            raise ValueError("Admission outside this session")
        scope = [hid for hid in self.blocks if hid in requested]
        rows = [r for hid in scope for r in self.blocks[hid]["rows"] if r["source"] == source and
                all(k in r and (r[k] in v if isinstance(v, list) else r[k] == v)
                    for k, v in (filters or {}).items())]
        refs = {r["ref"] for r in rows}
        missing = set(scope) - {r["hadm_id"] for r in rows}
        coverage = []
        if source == "medications":
            coverage = [self.blocks[h]["visit"] for h in scope if h != self.current]
            refs.update(v["ref"] for v in coverage)
            missing = {v["hadm_id"] for v in coverage if not v["prescription_coverage"]}
        if aggregate or group_by:
            columns = [group_by] if isinstance(group_by, str) else group_by or []
            groups = defaultdict(list)
            for row in rows:
                groups[tuple(row[k] for k in columns)].append(row)
            rows = []
            for key, members in groups.items():
                group = dict(zip(columns, key))
                group["event_ids"] = sorted({r["ref"] for r in members})
                if aggregate in (None, "count"):
                    group["count"] = len(group["event_ids"])
                else:
                    values = [r[field] for r in members if r[field] is not None]
                    op = {"max": max, "min": min, "sum": sum, "mean": lambda v: sum(v) / len(v)}[aggregate]
                    group[aggregate] = op(values) if values else None
                    if aggregate in ("max", "min") and values:
                        group["selected"] = [r["ref"] for r in members if r[field] == group[aggregate]]
                rows.append(group)
        if order_by:
            rows.sort(key=lambda r: (r[order_by] is None, r[order_by]), reverse=descending)
        self._log("query_records", args, refs, scope, sorted(missing))
        return deepcopy({"rows": rows, "coverage": coverage, "missing": sorted(missing)})

    def open_study(self, study_id, modality=None):
        matches = [(h, r) for h, b in self.blocks.items() for r in b["rows"]
                   if r["source"] in ("cxr", "ecg") and r["study_id"] == str(study_id)
                   and modality in (None, r["source"])]
        if len(matches) != 1:
            raise ValueError("Study unavailable or ambiguous")
        hid, row = matches[0]
        ref = row["ref"]
        path = self.blocks[hid]["media"][ref]
        if row["source"] == "cxr":
            result = {"images": [(self.root / name).read_bytes() for name in path]}
        else:
            prefix = self.root / path
            result = {"header": prefix.with_suffix(".hea").read_bytes(),
                      "waveform": prefix.with_suffix(".dat").read_bytes()}
        self.opened.add(ref)
        self._log("open_study", {"study_id": study_id, "modality": modality}, [ref], [hid])
        return {**row, **result}

    def call(self, tool, **args):
        if tool not in TOOLS:
            raise ValueError("Unknown benchmark tool")
        return getattr(self, tool)(**args)
