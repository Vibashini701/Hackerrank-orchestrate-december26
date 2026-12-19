import json
from agent.llm_retry import generate_with_retry
from typing import Any, Literal
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from agent.tools import get_case_context, query_performance, _query_table
from agent.vision import analyze_campaign_media


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float


class PrimaryMetric(BaseModel):
    name: str
    value: float | None = None
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class SecondaryMetric(BaseModel):
    name: str
    value: float | None = None
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    operator: str
    limit: float
    meets_limit: bool | None = None


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecItem(BaseModel):
    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str


class CampaignPlanOutput(BaseModel):
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecItem] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str


SYSTEM_INSTRUCTIONS = """You are a senior quantitative marketing strategist.
Produce a campaign allocation and creative recommendation plan strictly matching the JSON schema.

CRITICAL RULES:
1. TEMPORAL CUTOFF: Use ONLY data published/effective on or before `as_of`. Never use post-cutoff snapshots.
2. BUDGET & CAPS:
   - Total `allocation_usd` across `allocations_json` MUST NOT exceed `budget_usd`, `case_scopes` limits, or `ad_limits` caps (respecting shared caps and latest effective dates).
   - If the prompt specifies discrete full-block reservations ("No partial blocks"), allocate either the exact block amount or 0.
   - `unallocated_budget_usd` MUST equal `budget_usd - sum(allocation_usd)` (rollout allocations only; do not deduct proposed future A/B test costs).
3. GUARDRAILS & AUDITS:
   - Check the secondary limit (`secondary_operator` and `secondary_limit_pct`), minimum outcome thresholds, and any worst-case audit bounds mentioned in the question.
   - Do not fund any ad/scope that fails eligibility, placement rules, or the secondary metric limit.
   - If `net_value` is negative or no option qualifies, allocate `[]` and set `unallocated_budget_usd = budget_usd`.
4. CREATIVE & A/B COMPARISONS:
   - Cite exact timestamps (e.g., "00:03-00:04"), image details, or copy lines in `creative_recommendations_json` (`reference`) and `evidence_refs_json`.
   - For completed tests in `ab_tests.sqlite`, set `status="analyzed"`, list exact `comparison_id` and `arms`, and report both arms' metrics and whether isolation holds.
   - For proposed future tests, set `status="proposed"`, `comparison_id=null`, state `decision_rule`, and if prices/deadlines are given, compute `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline`.
"""


def _extract_referenced_deliveries(question: str, as_of: str) -> list[dict[str, Any]]:
    """Fetches any explicitly named peer delivery_XXXX extract mentioned in the question."""
    import re
    ids = re.findall(r"delivery_\d+", question)
    if not ids:
        return []
    deliveries = _query_table("delivery_report.sqlite", "delivery_id", ids, as_of=as_of)
    outcomes = _query_table("outcome_reports.sqlite", "delivery_id", ids, as_of=as_of)
    secondary = _query_table("secondary_reports.sqlite", "delivery_id", ids, as_of=as_of)
    return [{"deliveries": deliveries, "outcomes": outcomes, "secondary": secondary}]


def solve_case(
    row: dict[str, str],
    client: genai.Client,
    token_log: list[dict[str, Any]],
    model_name: str = "gemini-3.5-flash-lite",
) -> dict[str, Any]:
    """Runs end-to-end retrieval, multimodal inspection, and structured plan generation for one row."""
    case_id = row["case_id"]
    campaign_id = row["campaign_id"]
    as_of = row["as_of"]
    budget_usd = float(row["budget_usd"])

    ctx = get_case_context(case_id, campaign_id, as_of)
    scope_ids = [s["scope_id"] for s in ctx["scopes"] if "scope_id" in s]
    perf = query_performance(scope_ids, as_of)
    peer_refs = _extract_referenced_deliveries(row["question"], as_of)

    # Also include peer ads if referenced in peer deliveries
    peer_ad_ids = [
        d["ad_id"]
        for ref in peer_refs
        for d in ref.get("deliveries", [])
        if d.get("ad_id")
    ]
    peer_ads = (
        _query_table("ads.sqlite", "ad_id", peer_ad_ids, as_of=as_of)
        if peer_ad_ids
        else []
    )

    all_ads = ctx["ads"] + peer_ads
    media_notes = analyze_campaign_media(all_ads, client, token_log, model_name=model_name)

    payload = {
        "request": row,
        "campaign_brief": ctx["brief"],
        "case_scopes": ctx["scopes"],
        "ads": all_ads,
        "ad_limits": ctx["ad_limits"],
        "media_inspection_notes": media_notes,
        "performance": perf,
        "referenced_peer_extracts": peer_refs,
    }

    resp, model_name = generate_with_retry(
        client=client,
        contents=json.dumps(payload, default=str),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTIONS,
            response_mime_type="application/json",
            response_schema=CampaignPlanOutput,
            temperature=0.1,
        ),
        primary_model=model_name,
    )

    usage = getattr(resp, "usage_metadata", None)
    token_log.append(
        {
            "stage": "reasoning",
            "model": model_name,
            "case_id": case_id,
            "input_tokens": getattr(usage, "prompt_token_count", 0) or 0,
            "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
        }
    )

    plan_dict = json.loads(resp.text)

    # Deterministic arithmetic guardrail check
    allocs = plan_dict.get("allocations_json", [])
    total_alloc = round(sum(float(a.get("allocation_usd", 0)) for a in allocs), 2)
    if total_alloc > budget_usd + 1e-6:
        # Clamp proportionally if an LLM ever slightly overshoots
        scale = budget_usd / total_alloc
        for a in allocs:
            a["allocation_usd"] = round(float(a["allocation_usd"]) * scale, 2)
        total_alloc = round(sum(float(a["allocation_usd"]) for a in allocs), 2)

    unallocated = round(max(0.0, budget_usd - total_alloc), 2)
    # Use clean int formatting when whole numbers
    if unallocated.is_integer():
        unallocated = int(unallocated)
    for a in allocs:
        val = float(a["allocation_usd"])
        a["allocation_usd"] = int(val) if val.is_integer() else round(val, 2)

    return {
        "case_id": case_id,
        "allocations_json": json.dumps(allocs, ensure_ascii=False),
        "unallocated_budget_usd": unallocated,
        "decision_metrics_json": json.dumps(
            plan_dict.get("decision_metrics_json", []), ensure_ascii=False
        ),
        "creative_recommendations_json": json.dumps(
            plan_dict.get("creative_recommendations_json", []), ensure_ascii=False
        ),
        "comparisons_json": json.dumps(
            plan_dict.get("comparisons_json", []), ensure_ascii=False
        ),
        "evidence_refs_json": json.dumps(
            plan_dict.get("evidence_refs_json", []), ensure_ascii=False
        ),
        "rationale": plan_dict.get("rationale", "").strip(),
    }
