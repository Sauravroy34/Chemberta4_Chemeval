import argparse
import json
import os
import sys

from datasets import load_dataset

from utils.model import LiteLLMModel, HuggingFaceModel

HF_URI = "Ooo1/ChemEval"


def load_ds(limit: int = None):
    local_p = os.path.join(os.path.dirname(__file__), "..", "Chemeval", "data", "text-00000-of-00001.parquet")
    if os.path.exists(local_p):
        import pandas as pd
        from datasets import Dataset
        df = pd.read_parquet(local_p)
        ds = Dataset.from_pandas(df[["query", "target", "filename"]])
    else:
        ds = load_dataset(HF_URI, split="text").select_columns(["query", "target", "filename"])

    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None, help="Model name to use for evaluation")
    ap.add_argument("--name", required=True, help="Run name for output file")
    ap.add_argument("--max_new_tokens", type=int, default=4096, help="Maximum number of tokens")
    ap.add_argument("--temperature", type=float, default=0.0, help="Temperature for sampling")
    ap.add_argument("--max_model_len", type=int, default=None, help="Maximum context length for local models (default: model's own)")
    ap.add_argument("--tensor-parallel-size", type=int, default=None, help="GPUs for vLLM (default: all visible)")
    ap.add_argument("--backend", choices=["litellm", "hf"], required=True)
    ap.add_argument("--system-prompt", default="", help="Optional system prompt")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="Limit number of rows (for smoke test)")

    args = ap.parse_args()

    root = f"dataset_1times/{args.name}"
    os.makedirs(root, exist_ok=True)
    out_path = f"{root}/{args.name}_1t.json"

    ds = load_ds(args.limit)
    total = len(ds)

    if args.backend.lower() == "litellm":
        model = LiteLLMModel(args.model, temperature=args.temperature)
        gen = lambda qs: [model.generate(args.system_prompt, q)[0] for q in qs]
    else:
        model = HuggingFaceModel(
            temperature=args.temperature,
            model_name=args.model,
            max_new_tokens=args.max_new_tokens,
            max_model_len=args.max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
        )
        gen = lambda qs: model.generate_batch(args.system_prompt, qs)

    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(0, total, args.batch_size):
            rows = ds[i:i + args.batch_size]  # dict of lists
            answers = gen(rows["query"])
            for query, target, filename, answer in zip(rows["query"], rows["target"], rows["filename"], answers):
                f.write(
                    json.dumps(
                        {"query": query, "target": target, "filename": filename, "answer": answer},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            print(f"{min(i + args.batch_size, total)}/{total}")

    if args.backend == "litellm":
        print(f"Approx. cost: ${model.cost:.4f}")
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
