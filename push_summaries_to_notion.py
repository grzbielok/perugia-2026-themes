#!/usr/bin/env python3
"""
Push per-session summaries from ijf26_sessions.json into Notion pages.

Notion page structure (current):
  ## Zusammenfassung
  ---
  ## Transkript
  ...

We insert the summary as a block between the "Zusammenfassung" heading and
the horizontal rule. Idempotency: if a page already has non-empty content
between heading and rule, we skip (unless --force is set).

This script DOES NOT call any APIs directly. It writes a JSON plan file
that Claude Code uses to drive the Notion MCP tools.

Usage:
  python3 push_summaries_to_notion.py            # dry-run, prints plan
  python3 push_summaries_to_notion.py --plan     # write plan to push_plan.json
"""

import json
import sys
import re
from pathlib import Path

ROOT = Path(__file__).parent
SESSIONS_PATH = ROOT / "ijf26_sessions.json"
PLAN_PATH = ROOT / "push_plan.json"


def extract_page_id(notion_url: str) -> str:
    """Extract the 32-char Notion page ID from the trailing portion of a URL."""
    if not notion_url:
        return ""
    m = re.search(r"([0-9a-f]{32})$", notion_url)
    return m.group(1) if m else ""


def build_summary_block(s: dict) -> str:
    """Compose the markdown that goes BETWEEN the Zusammenfassung heading and the
    existing trailing ---. Layout:

        [summary paragraph]

        ---

        **Schlüsselpunkte:**
        - ...

        **Verbunden mit Konferenz-Themen:**
        - ...
    """
    parts = []
    summary = (s.get("summary") or "").strip()
    if summary:
        parts.append(summary)

    has_lists = bool((s.get("summary_key_points") or []) or (s.get("summary_themes") or []))
    if summary and has_lists:
        parts.append("")
        parts.append("---")

    pts = s.get("summary_key_points") or []
    if pts:
        parts.append("")
        parts.append("**Key points:**")
        for p in pts:
            parts.append(f"- {p}")
    themes = s.get("summary_themes") or []
    if themes:
        parts.append("")
        parts.append("**Related conference themes:**")
        for t in themes:
            parts.append(f"- {t}")
    return "\n".join(parts)


def main():
    write_plan = "--plan" in sys.argv
    sessions = json.loads(SESSIONS_PATH.read_text())

    plan = []
    skipped_no_summary = 0
    skipped_no_url = 0
    for s in sessions:
        if not s.get("summary"):
            skipped_no_summary += 1
            continue
        page_id = extract_page_id(s.get("notion_url") or "")
        if not page_id:
            skipped_no_url += 1
            continue
        block = build_summary_block(s)
        plan.append({
            "slug": s["slug"],
            "title": s["title"],
            "page_id": page_id,
            "notion_url": s["notion_url"],
            "old_str": "## Zusammenfassung\n---",
            "new_str": f"## Summary\n\n{block}\n\n---",
        })

    print(f"Sessions total: {len(sessions)}", file=sys.stderr)
    print(f"With summary: {len(plan)}", file=sys.stderr)
    print(f"Skipped (no summary): {skipped_no_summary}", file=sys.stderr)
    print(f"Skipped (no notion url): {skipped_no_url}", file=sys.stderr)

    if write_plan:
        PLAN_PATH.write_text(json.dumps(plan, ensure_ascii=False, indent=2))
        print(f"\nWrote {PLAN_PATH}", file=sys.stderr)
    else:
        # Print sample of first 3 entries for review
        print("\n=== Sample (first 3) ===", file=sys.stderr)
        for entry in plan[:3]:
            print(f"\n--- {entry['title']} ---")
            print(f"page_id: {entry['page_id']}")
            print("new_str preview:")
            print(entry["new_str"][:600])


if __name__ == "__main__":
    main()
