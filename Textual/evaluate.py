"""Evaluate a TEXT-split prediction file (output of Textual/create.py).

Input: JSON lines (or a JSON list) with at least query, target, filename, answer.
Rows are grouped by (filename, shot) -- the five Advanced-Knowledge files hold both shots and
are split by resolve_n_shot() -- and each group is scored by utils.metrics.evaluate_text_file.
"""
import json
import os
from collections import OrderedDict

from utils.metrics import evaluate_text_file
from utils.name_constants_text import METRICS_USED, TASK_CODE, TASK_NAME_EN, resolve_n_shot
from utils.parser import text_file_class
from utils.report import file_record, write_reports
from utils.store import Item


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _shown(rec):
    if rec["metrics"].get("skipped"):
        return "skipped"
    return "n/a" if rec["primary_score"] is None else rec["primary_score"]


def evaluate_textual(input_file, output_dir=None, skip_judge=False, shot="all",
                     judge_model="gpt-4o-2024-08-06"):
    rows = load_rows(input_file)
    items = []
    for i, r in enumerate(rows):
        n_shot = resolve_n_shot(r["filename"], r.get("query"))
        items.append(Item(idx=i, query=r.get("query", ""), gold=r["target"], answer=r.get("answer"),
                          filename=r["filename"], task_code=TASK_CODE[r["filename"]],
                          shot=f"{n_shot}shot"))
    if shot != "all":
        items = [it for it in items if it.shot == f"{shot}shot"]

    groups = OrderedDict()
    for it in items:
        groups.setdefault((it.filename, it.shot), []).append(it)

    judge = None
    if not skip_judge and any(text_file_class(f) == "Before_rating" for f, _ in groups):
        from utils.judge import Judge
        out_dir = output_dir or os.path.dirname(os.path.abspath(input_file))
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(input_file))[0]
        judge = Judge(judge_model, cache_path=os.path.join(out_dir, f"{stem}_judge_cache.jsonl"))

    records = []
    for (filename, sh), group in groups.items():
        metrics, notes = evaluate_text_file(filename, group, judge)
        records.append(file_record(filename, TASK_CODE[filename], TASK_NAME_EN[filename],
                                   METRICS_USED[filename][0], len(group), metrics, notes, shot=sh))
        print(f"[{sh}] {TASK_CODE[filename]:<13} {METRICS_USED[filename][0]:<11} "
              f"{_shown(records[-1]):>10}  {filename}")

    paths = write_reports(records, items, "text", input_file, output_dir)
    if judge is not None:
        print(f"Judge cost (new calls only): ${judge.cost:.4f}")
    for p in paths.values():
        print("Wrote", p)
    return records
