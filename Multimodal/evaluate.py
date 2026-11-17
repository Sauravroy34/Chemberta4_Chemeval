"""Evaluate a MULTIMODAL-split prediction file (output of Multimodal/create.py).

Input: JSON lines with at least query, target, file_path, img_name, answer.
Every row first goes through the LLM judge (extraction or scoring prompt, as in the official
pipeline), then through the rule-based extractor and metric of its evaluator folder.
The polarity file (极性_20.json) holds two tasks and is split by img_name (PC_ / PR_).
"""
import os
from collections import OrderedDict

from Textual.evaluate import _shown, load_rows
from utils.metrics import evaluate_image_file
from utils.name_constants_image import IMAGE_ROW_ROUTE, resolve_image_task
from utils.report import file_record, write_reports
from utils.store import Item


def evaluate_multimodal(input_file, output_dir=None, skip_judge=False, judge_model="gpt-4o-2024-08-06"):
    rows = load_rows(input_file)
    items = []
    for i, r in enumerate(rows):
        fp, img = r["file_path"], r.get("img_name")
        code, _ = resolve_image_task(fp, img)
        items.append(Item(idx=i, query=r.get("query", ""), gold=r["target"], answer=r.get("answer"),
                          filename=fp, task_code=code, shot="0shot", img_name=img))

    groups = OrderedDict()
    for it in items:
        key = it.filename
        if it.filename in IMAGE_ROW_ROUTE:          # split mixed file by img_name prefix
            prefix = next(p for p in IMAGE_ROW_ROUTE[it.filename] if (it.img_name or "").startswith(p))
            key = f"{it.filename} [{prefix}]"
        groups.setdefault(key, []).append(it)

    judge = None
    if not skip_judge:
        from utils.judge import Judge
        out_dir = output_dir or os.path.dirname(os.path.abspath(input_file))
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(input_file))[0]
        judge = Judge(judge_model, cache_path=os.path.join(out_dir, f"{stem}_judge_cache.jsonl"))

    records = []
    for key, group in groups.items():
        fp = group[0].filename
        code, metrics_used = resolve_image_task(fp, group[0].img_name)
        metrics, notes = evaluate_image_file(fp, group, judge)
        records.append(file_record(key, code, code, metrics_used[0], len(group), metrics, notes))
        print(f"{code:<13} {metrics_used[0]:<11} {_shown(records[-1]):>10}  {key}")

    paths = write_reports(records, items, "multimodal", input_file, output_dir)
    if judge is not None:
        print(f"Judge cost (new calls only): ${judge.cost:.4f}")
    for p in paths.values():
        print("Wrote", p)
    return records
