"""LLM judge used by ChemEval (default GPT-4o-2024-08-06, the judge named in the official
multimodal result files: "..._gpt4o_0806.json").

Only sends prompts and returns the raw replies; building prompts and turning replies into
scores lives in utils/individual_metrics/llm_score.py.

Replies are cached in a JSONL file keyed by (model, prompt), so re-running an evaluation does
not call (or bill) the judge again.
"""
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

DEFAULT_JUDGE_MODEL = "gpt-4o-2024-08-06"


class Judge:
    def __init__(self, model_name=DEFAULT_JUDGE_MODEL, cache_path=None, workers=8, max_retries=6):
        from utils.model import LiteLLMModel   # imported lazily: --skip-judge needs no litellm

        self.name = model_name
        self.model = LiteLLMModel(model_name=model_name, max_retries=max_retries, temperature=0.0)
        self.workers = workers
        self.cache_path = cache_path
        self.cache = {}
        self._lock = threading.Lock()
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        self.cache[rec["key"]] = rec["reply"]
                    except (json.JSONDecodeError, KeyError):
                        continue

    def _key(self, prompt):
        return hashlib.sha256(f"{self.name}\n{prompt}".encode("utf-8")).hexdigest()

    def _ask(self, prompt):
        key = self._key(prompt)
        if key in self.cache:
            return self.cache[key]
        reply = self.model.generate("", prompt)[0]
        if not reply:            # every retry failed -> don't cache, report as missing
            return None
        with self._lock:
            self.cache[key] = reply
            if self.cache_path:
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "reply": reply}, ensure_ascii=False) + "\n")
        return reply

    def ask_many(self, prompts):
        """Replies in the same order as `prompts` (None where the judge call failed)."""
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self._ask, prompts))

    @property
    def cost(self):
        return self.model.cost
