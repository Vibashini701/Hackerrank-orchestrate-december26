import json
from pathlib import Path
from typing import Any


def evaluate_prediction(
    request_row: dict[str, str], pred_row: dict[str, Any]
) -> tuple[str, list[str]]:
    """Audits Evidence, Reasoning, and Decision guardrails for a single case_id."""
    issues: list[str] = []
    budget = float(request_row["budget_usd"])

    # 1. JSON schema & array checks
    json_cols = [
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ]
    parsed: dict[str, list[Any]] = {}
    for col in json_cols:
        try:
            val = json.loads(pred_row[col])
            if not isinstance(val, list):
                issues.append(f"{col} is not a JSON array")
                val = []
            parsed[col] = val
        except Exception as exc:
            issues.append(f"{col} invalid JSON: {exc}")
            parsed[col] = []

    # 2. Decision check: budget math & secondary limit compliance
    allocs = parsed["allocations_json"]
    alloc_sum = sum(float(a.get("allocation_usd", 0)) for a in allocs)
    unalloc = float(pred_row.get("unallocated_budget_usd", 0))

    if alloc_sum > budget + 0.01:
        issues.append(f"Allocation ({alloc_sum}) exceeds budget ({budget})")
    if abs((alloc_sum + unalloc) - budget) > 0.01:
        issues.append(
            f"Budget mismatch: alloc ({alloc_sum}) + unalloc ({unalloc}) != {budget}"
        )

    funded_ads = {a.get("ad_variant_id") for a in allocs}
    for dm in parsed["decision_metrics_json"]:
        ad_id = dm.get("ad_variant_id")
        sec = dm.get("secondary", {})
        if ad_id in funded_ads and sec.get("meets_limit") is False:
            issues.append(f"Funded ad {ad_id} failed secondary metric limit")

    # 3. Evidence & Reasoning check
    if not parsed["evidence_refs_json"]:
        issues.append("Missing evidence_refs_json citations")
    if not str(pred_row.get("rationale", "")).strip():
        issues.append("Empty rationale")

    verdict = "PASS" if not issues else f"WARN ({'; '.join(issues)})"
    return verdict, issues


def write_evaluation_report(
    requests: list[dict[str, str]],
    predictions: list[dict[str, Any]],
    out_path: Path,
) -> None:
    pred_map = {p["case_id"]: p for p in predictions}
    lines = [
        "# Agent Evaluation Report",
        "",
        "| case_id | campaign_id | Evidence | Reasoning | Decision | Overall Verdict |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    pass_count = 0
    for req in requests:
        cid = req["case_id"]
        pred = pred_map.get(cid)
        if not pred:
            lines.append(
                f"| {cid} | {req['campaign_id']} | FAIL | FAIL | FAIL | FAIL (missing prediction) |"
            )
            continue
        verdict, issues = evaluate_prediction(req, pred)
        if verdict == "PASS":
            pass_count += 1
        ev_status = "PASS" if not any("evidence" in i.lower() for i in issues) else "WARN"
        rs_status = "PASS" if not any("rationale" in i.lower() or "json" in i.lower() for i in issues) else "WARN"
        dc_status = "PASS" if not any("budget" in i.lower() or "allocation" in i.lower() or "limit" in i.lower() for i in issues) else "WARN"
        lines.append(
            f"| {cid} | {req['campaign_id']} | {ev_status} | {rs_status} | {dc_status} | {verdict} |"
        )

    summary = [
        f"**Total Cases Evaluated:** {len(requests)}  ",
        f"**Passed All Deterministic Checks:** {pass_count}/{len(requests)}",
        "",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines[:2] + summary + lines[2:]), encoding="utf-8")


def write_usage_report(
    token_log: list[dict[str, Any]], num_requests: int, out_path: Path
) -> None:
    # Gemini 2.5 Flash standard pricing ($0.15 / 1M input, $0.60 / 1M output)
    PRICE_IN = 0.15 / 1_000_000
    PRICE_OUT = 0.60 / 1_000_000

    by_model: dict[str, dict[str, int]] = {}
    for entry in token_log:
        m = entry.get("model", "gemini-3.5-flash-lite")
        stats = by_model.setdefault(m, {"calls": 0, "in": 0, "out": 0})
        stats["calls"] += 1
        stats["in"] += int(entry.get("input_tokens", 0))
        stats["out"] += int(entry.get("output_tokens", 0))

    total_calls = sum(s["calls"] for s in by_model.values())
    total_in = sum(s["in"] for s in by_model.values())
    total_out = sum(s["out"] for s in by_model.values())
    total_tokens = total_in + total_out
    total_cost = total_in * PRICE_IN + total_out * PRICE_OUT
    denom = max(1, num_requests)

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model Name | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model_name, s in by_model.items():
        m_tot = s["in"] + s["out"]
        m_cost = s["in"] * PRICE_IN + s["out"] * PRICE_OUT
        lines.append(
            f"| Google | {model_name} | {s['calls']} | {s['in']:,} | {s['out']:,} | {m_tot:,} | ${m_cost:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Overall Totals & Per-Request Averages",
            "",
            f"- **Requests Processed:** {num_requests}",
            f"- **Total Model Calls:** {total_calls}",
            f"- **Total Input Tokens:** {total_in:,}",
            f"- **Total Output Tokens:** {total_out:,}",
            f"- **Total Tokens:** {total_tokens:,}",
            f"- **Average Tokens per Request:** {total_tokens / denom:,.1f}",
            f"- **Estimated Total Cost:** ${total_cost:.4f}",
            f"- **Estimated Cost per Request:** ${total_cost / denom:.6f}",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
