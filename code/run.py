import argparse
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from google import genai
from google.genai import types

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
DATASET_DIR = ROOT_DIR / "dataset"
sys.path.insert(0, str(CODE_DIR))

from agent.orchestrator import solve_case
from evaluation.evaluator import write_evaluation_report, write_usage_report

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _save_ordered(output_csv: Path, rows: list[dict[str, str]], results_map: dict[str, dict[str, str]]) -> int:
    ordered_results = [results_map[r["case_id"]] for r in rows if r["case_id"] in results_map]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(ordered_results)
    return len(ordered_results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument("--limit", type=int, default=0, help="Optional row cap for quick tests")
    parser.add_argument("--workers", type=int, default=3, help="Parallel threads")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in your environment before running.")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=90_000),
    )

    input_csv = (
        DATASET_DIR / "sample_marketing_requests.csv"
        if args.mode == "sample"
        else DATASET_DIR / "marketing_requests.csv"
    )
    output_csv = (
        ROOT_DIR / "sample_predictions.csv"
        if args.mode == "sample"
        else ROOT_DIR / "output.csv"
    )

    with input_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if args.limit > 0:
        rows = rows[: args.limit]

    existing: dict[str, dict[str, str]] = {}
    if output_csv.exists():
        with output_csv.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("case_id") and r.get("rationale"):
                    existing[r["case_id"]] = r

    pending = [r for r in rows if r["case_id"] not in existing]
    print(f"Loaded {len(rows)} requests ({len(existing)} cached, {len(pending)} to run)...", flush=True)

    token_log: list[dict] = []
    results_map = dict(existing)

    def _worker(r: dict[str, str]) -> dict[str, str]:
        local_tokens: list[dict] = []
        res = solve_case(r, client, local_tokens, model_name=args.model)
        token_log.extend(local_tokens)
        return res

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_worker, r): r["case_id"] for r in pending}
        done = 0
        for fut in as_completed(futures):
            cid = futures[fut]
            done += 1
            try:
                results_map[cid] = fut.result()
                saved_count = _save_ordered(output_csv, rows, results_map)
                print(f"[{done}/{len(pending)}] Saved {cid} (total {saved_count}/{len(rows)})", flush=True)
            except Exception as exc:
                print(f"[{done}/{len(pending)}] [ERROR] {cid}: {exc}", flush=True)

    ordered_results = [results_map[r["case_id"]] for r in rows if r["case_id"] in results_map]
    _save_ordered(output_csv, rows, results_map)
    print(f"Saved {len(ordered_results)} predictions to {output_csv}", flush=True)

    if args.mode == "full":
        write_evaluation_report(rows, ordered_results, CODE_DIR / "evaluation" / "evaluation.md")
        write_usage_report(token_log, len(rows), CODE_DIR / "evaluation" / "usage_report.md")
        print("Updated code/evaluation/evaluation.md and code/evaluation/usage_report.md", flush=True)


if __name__ == "__main__":
    main()
