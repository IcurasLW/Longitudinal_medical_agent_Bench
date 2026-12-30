"""Select real training cases and render their tool evidence and verified answers."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.evaluate_v2 import cases, score_case
from .benchmark_rules import DRUGS
from .qa_v2 import TEMPLATES
from .tasks_v2 import ACTIONS, DOSES, PHENOTYPES, deviation
from .tools_v2 import ToolSession, connect
from .verify_v2 import reference


TITLES = {"task1": "纵向证据检索与多模态推理", "task2": "用药策略变化预测"}
QA_NAMES = dict(zip(TEMPLATES, ("历史极值定位", "事件先后与时间间隔", "跨模态历史匹配",
                                "按条件筛选与计数", "陈述核查与反例查找", "跨次胸片对照"), strict=True))


def choose(directory):
    pool = defaultdict(list)
    for p, k in cases(directory, "train"):
        pool[p["task"]].append((p, k))

    def rank(item):
        return item[0]["visit_idx"], item[0]["case_id"]

    used = Counter()
    for label in ("recurrent", "first_observed", "ongoing", "prior_only", "never_observed"):
        group = [e for e in pool["task1"] if e[0]["kind"] in PHENOTYPES and e[1]["answer"]["course"] == label]
        if group:
            item = min(group, key=lambda e: (used[e[0]["kind"]], e[1]["recent_course"] == label, rank(e)))
            used[item[0]["kind"]] += 1
            yield item

    for kind in TEMPLATES:
        group = [e for e in pool["task1"] if e[0]["kind"] == kind]
        if group:
            yield min(group, key=lambda e: (e[1]["answer"].get("same_visit", False),
                                             e[1]["answer"].get("supported", False), rank(e)))

    def labels(item):
        values = item[1]["answer"]["medications"].values()
        return {v[field] for v in values for field in ("action", "dose_direction") if v[field]}

    remaining = set(ACTIONS + DOSES)
    group = [e for e in pool["task2"] if not e[1]["masked"]]
    while group and remaining:
        item = min(group, key=lambda e: (-len(labels(e) & remaining), rank(e)))
        if not labels(item) & remaining:
            break
        remaining -= labels(item)
        yield item


def dose(row):
    value = row["daily_dose"]
    amount = f"{value:g} {row['daily_unit']}/日" if value else "日剂量缺失"
    return f"{row['ingredient']} {row['route']} {amount}"


def display_evidence(row):
    source = row["source"]
    if source == "labs":
        value = f"{row['name']} {row['value']:g} {row['unit']}"
        if row.get("ref_low") is not None and row.get("ref_high") is not None:
            value += f"（参考区间 {row['ref_low']:g}–{row['ref_high']:g}）"
        return value
    if source == "ecg":
        return f"{row['ecg_time']}，心率 {row['hr_bpm']} bpm，QTc {row['qtc_bazett_ms']} ms"
    if source == "icu":
        return f"进入 ICU 时间 {row['intime']}"
    if source == "cxr":
        return f"胸片检查时间 {row['charttime']}"
    if source == "medications":
        return dose(row)
    raise ValueError("Unexpected sample evidence type")


def evidence_table(key, session, submission):
    rows = {r["ref"]: r for b in session.blocks.values() for r in b["rows"]}
    idx = {h: f"V{b['visit']['visit_idx']}" for h, b in session.blocks.items() if h != session.current}
    idx[session.current] = f"V{key['visit_idx']}（本次）"
    if key["kind"] in PHENOTYPES:
        lines = ["| 住院 | 首测与参考区间 | 表型 | 事件 |", "|---|---|---|---|"]
        for ref in key["sequence"]:
            row = rows[ref]
            status = "阳性" if deviation(key["kind"], row) else "阴性"
            lines.append(f"| {idx[row['hadm_id']]} | {display_evidence(row)} | {status} | `{ref}` |")
        return lines
    refs = dict.fromkeys([*submission["evidence"], *key["proofs"][0].get("scope", [])])
    lines = ["| 住院 | 检索到的证据 | 引用 |", "|---|---|---|"]
    for ref in refs:
        if ref.startswith("coverage:"):
            hid = int(ref.split(":")[1])
            value = "已核实处方来源" if session.blocks[hid]["visit"]["prescription_coverage"] else "处方来源缺失"
        else:
            row = rows[ref]
            hid, value = row["hadm_id"], display_evidence(row)
        lines.append(f"| {idx[hid]} · {hid} | {value} | `{ref}` |")
    return lines


def medication_table(key, session, db):
    lines = ["| 既往住院 | 出院前 48 小时的医嘱 |", "|---|---|"]
    for hid in session.history:
        b = session.blocks[hid]
        meds = [dose(r) for r in b["rows"] if r["source"] == "medications"]
        empty = "无匹配医嘱" if b["visit"]["prescription_coverage"] else "处方来源缺失"
        lines.append(f"| V{b['visit']['visit_idx']} · {hid} | {', '.join(meds) or empty} |")
    # Only the reviewer sees the following discharge outcome, fetched outside the agent session.
    outcome = db.execute("SELECT payload FROM records WHERE subject=? AND admission=? AND phase='past'",
                         (key["subject_id"], key["hadm_id"])).fetchone()[0]
    actual = [r for r in json.loads(outcome)["rows"] if r["source"] == "medications"]
    lines += ["", "### 仅供复核的本次出院结果", "", "本表来自截点后的出院摘要，Agent 输入和可调用工具均不含本表。", "",
              "| 药类 | 本次出院前医嘱 | 动作 | 剂量方向 |", "|---|---|---|---|"]
    for name in DRUGS:
        item = key["answer"]["medications"][name]
        drugs = ", ".join(dose(r) for r in actual if r["drug_class"] == name)
        lines.append(f"| {name} | {drugs or '无匹配医嘱'} | {item['action']} | {item['dose_direction'] or '—'} |")
    return lines


def initial_table(prompt):
    lines = ["| 事件 | 本次截点前已发布的观察 |", "|---|---|"]
    for row in prompt["current_input"]:
        lines.append(f"| `{row['ref']}` | {display_evidence(row)} |")
    if prompt["task"] == "task2":
        return ["### 本次观察", "", *lines]
    return ["<details>", "<summary>展开本次观察</summary>", "", *lines, "", "</details>"]


def render(index, prompt, key, session, submission, db):
    task = key["task"]
    calls = [f"`{c['tool']}(" + ", ".join(f"{k}={v!r}" for k, v in c.get("args", {}).items()) + ")`"
             for c in submission["calls"]]
    label = QA_NAMES.get(key["kind"], key["kind"])
    if key["kind"] in PHENOTYPES:
        label += " · " + key["answer"]["course"]
    if task == "task2":
        label = " / ".join(sorted({tag for v in key["answer"]["medications"].values()
                                   for tag in (v["action"], v["dose_direction"])
                                   if tag not in (None, "absent_both", "continue", "within_band")})) or "持续用药"
    lines = [f"## 样例 {index} · {label}", "", f"训练集 · `{key['case_id']}` · 第 {key['visit_idx']} 次住院",
             "", "**题目**", "", prompt["question"], "", *initial_table(prompt), "", "### 工具调用", ""]
    lines += [f"{i}. {call}" for i, call in enumerate(calls, 1)]
    lines += ["", "### 截点前可见的证据", ""]
    if task == "task2":
        lines += medication_table(key, session, db)
    else:
        lines += evidence_table(key, session, submission)
    if key["kind"] == "peak_cxr":
        lines += ["", "两份原片均已通过工具读取。以下答案来自报告抽取标签，1 表示可见积液，0 表示未见，尚未人工复核。"]
    payload = {name: value for name, value in submission.items() if name in ("answer", "evidence")}
    lines += ["", "### 参考答案", "", "```json", json.dumps(payload, ensure_ascii=False, indent=2), "```", ""]
    return lines


def generate(directory, root, output):
    output.mkdir(parents=True, mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        counts = render_pages(directory, root, Path(tmp))
        for stale in output.glob("task3.md"):
            stale.unlink()
        for page in Path(tmp).iterdir():
            page.replace(output / page.name)
    return counts


def render_pages(directory, root, output):
    pages = {t: [f"# 任务 {t[-1]}　{title}", "", "以下训练集样例由代码筛选并回放工具调用。完整初始输入见 [questions.jsonl](questions.jsonl)，可按 `case_id` 查找。", ""]
             for t, title in TITLES.items()}
    counts = Counter()
    with (closing(connect(directory)) as db,
          (output / "questions.jsonl").open("w", encoding="utf-8") as prompts,
          (output / "reference.jsonl").open("w", encoding="utf-8") as predictions):
        for prompt, key in choose(directory):
            session = ToolSession(db, prompt, root)
            submission = reference(key)
            score = score_case(key, submission, session)
            if score["joint"] != 1:
                raise ValueError("Generated sample did not pass scoring")
            for handle, row in ((prompts, prompt), (predictions, submission)):
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            t = key["task"]
            counts[t] += 1
            pages[t] += render(counts[t], prompt, key, session, submission, db)
    index = ["# MIMIC-IV 两任务样例", "", "全部取自本地训练集，按题型覆盖和住院序号确定性选取。每题都已用评分器回放并核验引用。", ""]
    for task, title in TITLES.items():
        (output / f"{task}.md").write_text("\n".join(pages[task]), encoding="utf-8")
        index.append(f"- [任务 {task[-1]}　{title}]({task}.md) · {counts[task]} 例")
    index += ["", "[模型初始输入](questions.jsonl)与[参考提交](reference.jsonl)按 `case_id` 一一对应。",
              "参考提交由生成器根据真值构造，用于验证代码。请将患者级样例保留在获准使用 MIMIC 的环境中。", ""]
    (output / "index.md").write_text("\n".join(index), encoding="utf-8")
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark_dir", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("/home/a1866823/Project/Dataset/MIMIC-IV"))
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.benchmark_dir, args.data_dir, args.out_dir)))


if __name__ == "__main__":
    main()
