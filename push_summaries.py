#!/usr/bin/env python3
"""
Push per-session summaries to Notion via REST API.

Idempotent: if a page already has a "## Summary" heading, it is skipped.
For pages still containing "## Zusammenfassung", the heading is renamed
and the summary block (paragraph + divider + key points + themes) is
inserted after the heading.

Rate-limited and retry-on-failure. Progress is saved to push_progress.json.

Usage:
  export NOTION_TOKEN="ntn_..."
  python3 push_summaries.py            # process all 143
  python3 push_summaries.py --dry-run  # show plan, don't push
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import urllib.request
import urllib.error

ROOT = Path(__file__).parent
SESSIONS_PATH = ROOT / "ijf26_sessions.json"
PROGRESS_PATH = ROOT / "push_progress.json"

TOKEN = os.environ.get("NOTION_TOKEN", "")
if not TOKEN:
    raise SystemExit("NOTION_TOKEN env var not set. Add to ~/.zshenv: export NOTION_TOKEN=ntn_...")

API = "https://api.notion.com/v1"
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Notion-Version": "2022-06-28",
    "Content-Type": "application/json",
}

RATE_LIMIT_SLEEP = 0.4  # ≈2.5 req/s (Notion allows 3 req/s)
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0


# ---------------- API helpers ----------------

def api_request(method: str, path: str, body=None, retries: int = MAX_RETRIES):
    url = f"{API}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, method=method, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            try:
                err_body = e.read().decode()
            except Exception:
                err_body = "(no body)"
            last_err = f"HTTP {e.code}: {err_body[:300]}"
            # 429 → wait longer, 5xx → retry
            if e.code == 429:
                time.sleep(5)
            elif 500 <= e.code < 600:
                time.sleep(RETRY_BACKOFF ** attempt)
            else:
                # 4xx other than 429 = unlikely to fix with retry
                raise RuntimeError(last_err) from e
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = f"network: {e}"
            time.sleep(RETRY_BACKOFF ** attempt)
    raise RuntimeError(f"api_request failed after {retries} retries: {last_err}")


def get_page_children(page_id: str):
    return api_request("GET", f"/blocks/{page_id}/children?page_size=100")["results"]


def update_block(block_id: str, body):
    return api_request("PATCH", f"/blocks/{block_id}", body)


def append_children(parent_id: str, blocks, after: str = None):
    body = {"children": blocks}
    if after:
        body["after"] = after
    return api_request("PATCH", f"/blocks/{parent_id}/children", body)


# ---------------- block factories ----------------

def text_obj(content: str, bold: bool = False):
    return {
        "type": "text",
        "text": {"content": content},
        "annotations": {"bold": bold, "italic": False, "strikethrough": False,
                        "underline": False, "code": False, "color": "default"},
    }


def heading2(text: str):
    return {"object": "block", "type": "heading_2",
            "heading_2": {"rich_text": [text_obj(text)]}}


def paragraph(rich_text):
    return {"object": "block", "type": "paragraph",
            "paragraph": {"rich_text": rich_text}}


def bulleted(text: str):
    return {"object": "block", "type": "bulleted_list_item",
            "bulleted_list_item": {"rich_text": [text_obj(text)]}}


def divider():
    return {"object": "block", "type": "divider", "divider": {}}


# ---------------- page helpers ----------------

def extract_page_id(notion_url: str) -> str:
    m = re.search(r"([0-9a-f]{32})$", notion_url or "")
    return m.group(1) if m else ""


def heading_text(block) -> str:
    rt = block.get(block["type"], {}).get("rich_text", [])
    return "".join(r.get("plain_text", "") for r in rt).strip()


def find_summary_anchor(children):
    """Return (heading_block_id, current_heading_text, next_divider_block_id) or None."""
    heading_id = None
    heading_text_val = None
    for i, b in enumerate(children):
        if b["type"] in ("heading_1", "heading_2", "heading_3"):
            t = heading_text(b)
            if t in ("Zusammenfassung", "Summary"):
                heading_id = b["id"]
                heading_text_val = t
                # find next divider
                for j in range(i + 1, len(children)):
                    if children[j]["type"] == "divider":
                        return (heading_id, heading_text_val, children[j]["id"])
                return (heading_id, heading_text_val, None)
    return None


def is_already_populated(children, heading_id):
    """Check if there is non-empty content between heading and next divider."""
    after_heading = False
    for b in children:
        if b["id"] == heading_id:
            after_heading = True
            continue
        if not after_heading:
            continue
        if b["type"] == "divider":
            return False  # reached divider without finding content
        if b["type"] == "paragraph":
            rt = b.get("paragraph", {}).get("rich_text", [])
            if any(r.get("plain_text", "").strip() for r in rt):
                return True
        if b["type"] in ("bulleted_list_item", "numbered_list_item"):
            return True
    return False


# ---------------- main push logic ----------------

def push_session(session, dry_run: bool = False) -> dict:
    page_id = extract_page_id(session.get("notion_url") or "")
    if not page_id:
        return {"status": "skip", "reason": "no notion_url"}

    children = get_page_children(page_id)
    anchor = find_summary_anchor(children)
    if not anchor:
        return {"status": "skip", "reason": "no Zusammenfassung/Summary heading"}

    heading_id, current_heading, next_divider_id = anchor

    # Idempotency: already populated under Summary heading → skip
    if current_heading == "Summary" and is_already_populated(children, heading_id):
        return {"status": "skip", "reason": "already pushed"}

    if dry_run:
        return {"status": "dry-run", "page_id": page_id, "current_heading": current_heading}

    # 1. Rename heading to "Summary" if still "Zusammenfassung"
    if current_heading == "Zusammenfassung":
        update_block(heading_id, {"heading_2": {"rich_text": [text_obj("Summary")]}})
        time.sleep(RATE_LIMIT_SLEEP)

    # 2. Build new blocks
    blocks = []
    summary_text = (session.get("summary") or "").strip()
    if summary_text:
        blocks.append(paragraph([text_obj(summary_text)]))

    has_lists = bool((session.get("summary_key_points") or []) or (session.get("summary_themes") or []))
    if summary_text and has_lists:
        blocks.append(divider())

    pts = session.get("summary_key_points") or []
    if pts:
        blocks.append(paragraph([text_obj("Key points:", bold=True)]))
        for p in pts:
            blocks.append(bulleted(p))

    themes = session.get("summary_themes") or []
    if themes:
        blocks.append(paragraph([text_obj("Related conference themes:", bold=True)]))
        for t in themes:
            blocks.append(bulleted(t))

    if not blocks:
        return {"status": "skip", "reason": "empty summary"}

    # 3. Insert blocks AFTER the heading (before existing divider)
    append_children(page_id, blocks, after=heading_id)
    return {"status": "ok"}


def main():
    dry_run = "--dry-run" in sys.argv
    sessions = json.loads(SESSIONS_PATH.read_text())
    targets = [s for s in sessions if s.get("summary")]
    print(f"Sessions to push: {len(targets)}", file=sys.stderr)

    progress = {}
    if PROGRESS_PATH.exists():
        progress = json.loads(PROGRESS_PATH.read_text())
        print(f"Loaded progress for {len(progress)} sessions", file=sys.stderr)

    stats = {"ok": 0, "skip": 0, "fail": 0}
    for i, s in enumerate(targets, 1):
        slug = s["slug"]
        if slug in progress and progress[slug].get("status") in ("ok", "skip"):
            stats[progress[slug]["status"]] += 1
            continue

        try:
            res = push_session(s, dry_run=dry_run)
        except Exception as e:
            res = {"status": "fail", "error": str(e)[:200]}

        status = res["status"]
        if status == "dry-run":
            print(f"[{i:3d}/{len(targets)}] {slug[:55]}: would push (heading='{res.get('current_heading')}')", file=sys.stderr)
        else:
            stats[status] = stats.get(status, 0) + 1
            marker = {"ok": "✓", "skip": "↷", "fail": "✗"}.get(status, "?")
            reason = res.get("reason") or res.get("error") or ""
            print(f"[{i:3d}/{len(targets)}] {marker} {slug[:55]} {reason}", file=sys.stderr)
            progress[slug] = res
            PROGRESS_PATH.write_text(json.dumps(progress, indent=2, ensure_ascii=False))

        time.sleep(RATE_LIMIT_SLEEP)

    print(f"\n=== DONE ===", file=sys.stderr)
    for k, v in stats.items():
        print(f"  {k}: {v}", file=sys.stderr)


if __name__ == "__main__":
    main()
