from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Item:
    """One benchmark row, carried through parsing -> (judge) -> metrics."""
    idx: int
    query: str
    gold: Any
    answer: Any                          # raw model answer
    filename: str                        # text: `filename` column, image: `file_path` column
    task_code: str = ""
    shot: str = "0shot"
    img_name: Optional[str] = None
    extracted: Any = None                # answer after the rule-based parser
    judge_output: Optional[str] = None   # raw LLM-judge reply (LLM-scored / LLM-extracted rows)
    scores: dict = field(default_factory=dict)   # per-item metric values


@dataclass
class FileScore:
    n: int
    metrics: dict
    item_vals: dict = field(default_factory=dict)   # metric -> per-item values (None = excluded)
    rows: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    category: str = ""
    task: str = ""
