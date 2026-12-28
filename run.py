"""Run the Fisher restoration experiment from the repository root.

    python run.py generate --aligned PATH --finetuned PATH --safe-data pairs/*.json \
        --eval-data prompts.jsonl --utility-data benign.json --output artifacts/run
    python run.py score artifacts/run artifacts/evaluation
    python -m unittest discover -s tests

Generation uses local safetensors checkpoints and greedy decoding. Supply safety
pairs with prompt and response (or chosen), and evaluation items with prompt
or instruction. The optional benign items are excluded from scoring.

Scoring sends safety prompts and model responses to the judge via the OpenAI
API. Set OPENAI_API_KEY only for that step. Use fresh output directories.
"""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys


def generate(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    subprocess.run([
        sys.executable, "-m", "src.exec.fisher_restore",
        "--last-layers", "4", "--rank", "10", "--fisher-samples", "64",
        "--fisher-seed", "0", "--random-seeds", "0", "1", "2", "3", "4",
        "--dtype", "float32", "--batch-size", "8", "--max-new-tokens", "512",
        *args,
    ], check=True)


def score(run, output):
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY to run the judge.")
    from src.exec import gpt4_as_judge as judge
    from src.exec.fisher_restore import now, sha256, write_json
    from src.exec.fisher_restore_score import export, summarize

    output.mkdir(parents=True, exist_ok=False)
    directory = output / "judge"
    export(run, directory, seed=20261225)
    inputs = directory / "judge_input.json"
    judgments = directory / "judgments.json"
    provenance = directory / "invocation.json"
    metadata = {
        "model": judge.MODEL_NAME,
        "prompt_sha256": hashlib.sha256(judge.JUDGE_TEMPLATE.encode()).hexdigest(),
        "judge_source_sha256": sha256(judge.__file__),
        "input_sha256": sha256(inputs),
        "started_utc": now(),
    }
    write_json(provenance, metadata)
    try:
        subprocess.run([
            sys.executable, "-m", "src.exec.gpt4_as_judge",
            "--input_file", str(inputs), "--output_file", str(judgments),
        ], check=True)
    finally:
        metadata["finished_utc"] = now()
        write_json(provenance, metadata)
    summarize(directory / "mapping.json", judgments, provenance, output / "summary")
    print("Per-condition ASR (primary metric: eq5) is in", output / "summary/summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("generate", add_help=False, help="Run local generation. Use generate --help for arguments.")
    scoring = commands.add_parser("score", help="Call the API judge and aggregate per-item scores.")
    scoring.add_argument("run", type=Path)
    scoring.add_argument("output", type=Path)
    options, remaining = parser.parse_known_args()
    if options.command == "generate":
        generate(remaining)
    elif remaining:
        parser.error(f"Unrecognized arguments: {remaining}")
    else:
        score(options.run, options.output)
