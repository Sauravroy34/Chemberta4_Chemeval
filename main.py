"""ChemEval Main Entrypoint.

Allows running either:
  1. `create` (generate model predictions)
  2. `evaluate` (compute metrics and aggregated scores)

Across:
  - Modality: `text` or `image` (multimodal)
  - Shots: `0`, `3`, or `all` (for text tasks)
  - Optional flag: `--skip-judge` (skips LLM-as-judge tasks)
"""

import argparse
import os
import sys

# Ensure repo root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))


def build_parser():
    parser = argparse.ArgumentParser(
        description="ChemEval Benchmark: Evaluation & Prediction Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Allow either positional mode or flag --mode
    subparsers = parser.add_subparsers(dest="subcommand", help="Action to perform: 'create' or 'evaluate'")

    # ------------------ CREATE SUBCOMMAND ------------------
    create_parser = subparsers.add_parser("create", help="Generate model predictions")
    create_parser.add_argument(
        "--modality",
        "--type",
        dest="modality",
        choices=["text", "image", "multimodal"],
        default="text",
        help="Modality split to run",
    )
    create_parser.add_argument("--model", required=True, help="Model identifier (LiteLLM model string or HF repo)")
    create_parser.add_argument("--name", required=True, help="Run name identifier")
    create_parser.add_argument("--backend", choices=["litellm", "hf", "anthropic-batch", "openai-batch"], default="litellm")
    create_parser.add_argument("--limit", type=int, default=None, help="Limit number of rows for testing")
    create_parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    create_parser.add_argument("--max-new-tokens", type=int, default=4096, help="Max tokens to generate")
    create_parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    create_parser.add_argument("--system-prompt", default="", help="Optional system prompt")
    create_parser.add_argument("--max-model-len", type=int, default=None, help="vLLM context length (hf backend)")
    create_parser.add_argument("--tensor-parallel-size", type=int, default=None, help="GPUs for vLLM (default: all visible)")

    # ------------------ EVALUATE SUBCOMMAND ------------------
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate model predictions")
    eval_parser.add_argument(
        "--modality",
        "--type",
        dest="modality",
        choices=["text", "image", "multimodal"],
        default="text",
        help="Modality split of predictions",
    )
    eval_parser.add_argument("--input", "-i", required=True, help="Path to predictions JSON or JSONL file")
    eval_parser.add_argument("--output-dir", "-o", default=None, help="Directory to save output score JSONs")
    eval_parser.add_argument("--shot", choices=["0", "3", "all"], default="all", help="Shot setting to filter/evaluate")
    eval_parser.add_argument("--skip-judge", action="store_true", help="Skip metrics that require an LLM judge")
    eval_parser.add_argument("--judge-model", default="gpt-4o-2024-08-06", help="LiteLLM model string for LLM judge")

    # Top-level fallback arguments for direct invocations like:
    # python main.py --mode evaluate --type text --input ...
    parser.add_argument("--mode", choices=["create", "evaluate"], default=None, help="Action mode")
    parser.add_argument("--modality", "--type", dest="top_modality", choices=["text", "image", "multimodal"], default="text")
    parser.add_argument("--input", "-i", default=None, help="Path to predictions file")
    parser.add_argument("--output-dir", "-o", default=None, help="Output directory")
    parser.add_argument("--shot", choices=["0", "3", "all"], default="all", help="Shot setting")
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM judge")
    parser.add_argument("--judge-model", default="gpt-4o-2024-08-06", help="Judge model")
    parser.add_argument("--model", default=None, help="Model identifier")
    parser.add_argument("--name", default=None, help="Run name")
    parser.add_argument("--backend", choices=["litellm", "hf", "anthropic-batch", "openai-batch"], default="litellm")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)

    return parser


def run_create(args):
    modality = getattr(args, "modality", None) or getattr(args, "top_modality", "text")
    if modality in ("image", "multimodal"):
        from Multimodal.create import main as mm_create_main
        # Re-set sys.argv for multimodal create
        sys_argv = [
            "create.py",
            "--backend", args.backend,
            "--model", args.model,
            "--name", args.name,
            "--sys-prompt", getattr(args, "system_prompt", ""),
            "--batch-size", str(args.batch_size),
        ]
        if args.limit:
            sys_argv.extend(["--limit", str(args.limit)])
        if args.max_new_tokens:
            sys_argv.extend(["--max-new-tokens", str(args.max_new_tokens)])
        if args.max_model_len:
            sys_argv.extend(["--max-model-len", str(args.max_model_len)])
        if args.tensor_parallel_size:
            sys_argv.extend(["--tensor-parallel-size", str(args.tensor_parallel_size)])
        sys.argv = sys_argv
        mm_create_main()
    else:
        if args.backend not in ("litellm", "hf"):
            raise SystemExit(f"--backend {args.backend} is only supported for --modality image")
        from Textual.create import main as text_create_main
        sys_argv = [
            "create.py",
            "--backend", args.backend,
            "--model", args.model,
            "--name", args.name,
            "--system-prompt", getattr(args, "system_prompt", ""),
            "--batch-size", str(args.batch_size),
            "--temperature", str(args.temperature),
            "--max_new_tokens", str(args.max_new_tokens),
        ]
        if args.limit:
            sys_argv.extend(["--limit", str(args.limit)])
        if args.max_model_len:
            sys_argv.extend(["--max_model_len", str(args.max_model_len)])
        if args.tensor_parallel_size:
            sys_argv.extend(["--tensor-parallel-size", str(args.tensor_parallel_size)])
        sys.argv = sys_argv
        text_create_main()


def run_evaluate(args):
    modality = getattr(args, "modality", None) or getattr(args, "top_modality", "text")
    input_file = args.input
    if not input_file:
        raise ValueError("--input file is required for evaluation")

    output_dir = args.output_dir
    skip_judge = args.skip_judge
    judge_model = getattr(args, "judge_model", "gpt-4o-2024-08-06")
    shot = getattr(args, "shot", "all")

    if modality in ("image", "multimodal"):
        from Multimodal.evaluate import evaluate_multimodal
        print(f"Running Multimodal Evaluation on: {input_file}")
        print(f"Skip judge: {skip_judge}")
        evaluate_multimodal(
            input_file=input_file,
            output_dir=output_dir,
            skip_judge=skip_judge,
            judge_model=judge_model,
        )
    else:
        from Textual.evaluate import evaluate_textual
        print(f"Running Textual Evaluation on: {input_file}")
        print(f"Shot setting: {shot} | Skip judge: {skip_judge}")
        evaluate_textual(
            input_file=input_file,
            output_dir=output_dir,
            skip_judge=skip_judge,
            shot=shot,
            judge_model=judge_model,
        )


def main():
    parser = build_parser()
    args = parser.parse_args()

    mode = args.subcommand or args.mode
    if not mode:
        parser.print_help()
        sys.exit(1)

    if mode == "create":
        run_create(args)
    elif mode == "evaluate":
        run_evaluate(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
