import sqlite3
from pathlib import Path
from typing import Any

# Resolves to the dataset/ folder at the repository root
DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"


def get_db(db_name: str) -> sqlite3.Connection:
    """Opens a read-only SQLite connection with dictionary-style row access."""
    db_path = DATASET_DIR / db_name
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def inspect_all_schemas() -> dict[str, dict[str, list[str]]]:
    """Helper to inspect every table and column across all SQLite files in dataset/."""
    schemas: dict[str, dict[str, list[str]]] = {}
    for db_file in sorted(DATASET_DIR.glob("*.sqlite")):
        with get_db(db_file.name) as conn:
            tables = [
                r["name"]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            ]
            schemas[db_file.name] = {}
            for table in tables:
                cols = [
                    r["name"]
                    for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
                ]
                schemas[db_file.name][table] = cols
    return schemas


def _filter_by_cutoff(rows: list[dict[str, Any]], as_of: str) -> list[dict[str, Any]]:
    """Enforces temporal cutoff (<= as_of) using whichever date column exists on the row."""
    date_keys = ("published_date", "effective_date", "as_of", "report_date", "date")
    filtered = []
    for row in rows:
        keep = True
        for key in date_keys:
            val = row.get(key)
            if val and isinstance(val, str) and len(val) >= 10:
                if val[:10] > as_of[:10]:
                    keep = False
                    break
        if keep:
            filtered.append(row)
    return filtered


def _query_table(
    db_name: str,
    where_col: str | None = None,
    where_vals: list[Any] | None = None,
    as_of: str | None = None,
) -> list[dict[str, Any]]:
    """Queries the primary table in a SQLite database and optionally filters by column & as_of."""
    with get_db(db_name) as conn:
        table_row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' LIMIT 1"
        ).fetchone()
        if not table_row:
            return []
        table = table_row["name"]

        if where_col and where_vals is not None:
            if not where_vals:
                return []
            cols = {
                r["name"]
                for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if where_col in cols:
                placeholders = ",".join("?" for _ in where_vals)
                cursor = conn.execute(
                    f"SELECT * FROM {table} WHERE {where_col} IN ({placeholders})",
                    where_vals,
                )
            else:
                cursor = conn.execute(f"SELECT * FROM {table}")
        else:
            cursor = conn.execute(f"SELECT * FROM {table}")

        rows = [dict(r) for r in cursor.fetchall()]

    if as_of:
        rows = _filter_by_cutoff(rows, as_of)
    return rows


def get_case_context(case_id: str, campaign_id: str, as_of: str) -> dict[str, Any]:
    """Retrieves the campaign brief, case scopes, ads, and active ad limits as of `as_of`."""
    brief_path = DATASET_DIR / "campaign_briefs" / f"{campaign_id}.md"
    brief_text = brief_path.read_text(encoding="utf-8") if brief_path.exists() else ""

    scopes = _query_table("case_scopes.sqlite", "case_id", [case_id], as_of=as_of)
    ads = _query_table("ads.sqlite", "campaign_id", [campaign_id], as_of=as_of)
    ad_ids = [a["ad_id"] for a in ads if "ad_id" in a]
    ad_limits = _query_table("ad_limits.sqlite", "ad_id", ad_ids, as_of=as_of)

    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": as_of,
        "brief": brief_text,
        "scopes": scopes,
        "ads": ads,
        "ad_limits": ad_limits,
    }


def query_performance(scope_ids: list[str], as_of: str) -> dict[str, Any]:
    """Fetches deliveries, outcomes, secondary metrics, video segments, and A/B tests <= as_of."""
    deliveries = _query_table(
        "delivery_report.sqlite", "scope_id", scope_ids, as_of=as_of
    )
    delivery_ids = [d["delivery_id"] for d in deliveries if "delivery_id" in d]

    outcomes = _query_table(
        "outcome_reports.sqlite", "delivery_id", delivery_ids, as_of=as_of
    )
    secondary = _query_table(
        "secondary_reports.sqlite", "delivery_id", delivery_ids, as_of=as_of
    )
    video_segments = _query_table(
        "video_segment_metrics.sqlite", "delivery_id", delivery_ids, as_of=as_of
    )
    ab_tests = _query_table("ab_tests.sqlite", as_of=as_of)

    return {
        "deliveries": deliveries,
        "outcomes": outcomes,
        "secondary": secondary,
        "video_segments": video_segments,
        "ab_tests": ab_tests,
    }


if __name__ == "__main__":
    import json

    print("=== SQLite Schemas ===")
    print(json.dumps(inspect_all_schemas(), indent=2))

    print("\n=== Sample Case (case_36) Context ===")
    ctx = get_case_context("case_36", "campaign_02", "2026-12-16")
    print(f"Scopes found: {len(ctx['scopes'])}, Ads found: {len(ctx['ads'])}")
    scope_ids = [s["scope_id"] for s in ctx["scopes"] if "scope_id" in s]
    perf = query_performance(scope_ids, "2026-12-16")
    print(
        f"Deliveries: {len(perf['deliveries'])}, "
        f"Outcomes: {len(perf['outcomes'])}, "
        f"Secondary: {len(perf['secondary'])}"
    )
