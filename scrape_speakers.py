#!/usr/bin/env python3
"""
Scrape speakers + event description for each IJF26 session.

Reads ijf26_sessions.json, fetches each session page, parses out:
  - speakers: [{name, role, profile_url}]
  - description: official event description (HTML stripped)

Writes back to the same file (in-place, idempotent — only fetches if speakers missing).
"""

import json
import re
import sys
import time
import urllib.request
from html import unescape
from pathlib import Path

ROOT = Path(__file__).parent
SESSIONS_PATH = ROOT / "ijf26_sessions.json"

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}


def fetch(url: str, retries: int = 3) -> str:
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            return urllib.request.urlopen(req, timeout=15).read().decode("utf-8", errors="replace")
        except Exception as e:
            if i == retries - 1:
                raise
            time.sleep(2 ** i)


SPEAKER_BLOCK_RE = re.compile(r'<a href="(/speaker/[^"]+)">\s*<div[^>]*class="[^"]*mks_author_widget[^"]*"[^>]*>(.*?)</div>\s*</a>', re.S)
H3_RE = re.compile(r"<h3[^>]*>(.*?)</h3>", re.S)
P_RE = re.compile(r"<p[^>]*>(.*?)</p>", re.S)
TAG_RE = re.compile(r"<[^>]+>")


def strip_tags(s: str) -> str:
    return unescape(TAG_RE.sub("", s)).strip()


def parse_speakers(html: str):
    speakers = []
    for href, block in SPEAKER_BLOCK_RE.findall(html):
        name_m = H3_RE.search(block)
        role_m = P_RE.search(block)
        name = strip_tags(name_m.group(1)) if name_m else ""
        role = strip_tags(role_m.group(1)) if role_m else ""
        if name:
            speakers.append({
                "name": name,
                "role": role,
                "profile_url": "https://www.journalismfestival.com" + href,
            })
    return speakers


DESC_RE = re.compile(r'<div[^>]*class="EventDescription"[^>]*>(.*?)</div>\s*(?:</div>|<div)', re.S)


def parse_description(html: str) -> str:
    m = DESC_RE.search(html)
    if not m:
        return ""
    inner = m.group(1)
    # collapse paragraphs into newlines
    inner = re.sub(r"<p[^>]*>", "\n\n", inner)
    inner = re.sub(r"</p>", "", inner)
    inner = TAG_RE.sub("", inner)
    return unescape(re.sub(r"\n{3,}", "\n\n", inner)).strip()


def main():
    sessions = json.loads(SESSIONS_PATH.read_text())
    n = len(sessions)
    enriched = sum(1 for s in sessions if s.get("speakers"))
    print(f"{n} sessions total, {enriched} already have speakers", file=sys.stderr)

    failed = []
    for i, s in enumerate(sessions):
        if s.get("speakers"):
            continue
        url = s["url"]
        slug = s["slug"]
        print(f"[{i+1}/{n}] {slug[:60]}", end=" ... ", file=sys.stderr, flush=True)
        try:
            html = fetch(url)
        except Exception as e:
            print(f"FETCH FAIL: {e}", file=sys.stderr)
            failed.append(slug)
            continue

        speakers = parse_speakers(html)
        description = parse_description(html)
        s["speakers"] = speakers
        s["description"] = description
        print(f"speakers={len(speakers)}, desc={len(description)}ch", file=sys.stderr)

        # save every 10 entries (resilience against interruption)
        if (i + 1) % 10 == 0:
            SSESSIONS_PATH = SESSIONS_PATH
            SSESSIONS_PATH.write_text(json.dumps(sessions, ensure_ascii=False, indent=2))
        time.sleep(0.4)

    SESSIONS_PATH.write_text(json.dumps(sessions, ensure_ascii=False, indent=2))

    # summary
    with_speakers = sum(1 for s in sessions if s.get("speakers"))
    with_desc = sum(1 for s in sessions if s.get("description"))
    total_speakers = sum(len(s.get("speakers") or []) for s in sessions)
    print(f"\n=== DONE ===", file=sys.stderr)
    print(f"Sessions with speakers: {with_speakers}/{n}", file=sys.stderr)
    print(f"Sessions with description: {with_desc}/{n}", file=sys.stderr)
    print(f"Total speakers across sessions: {total_speakers}", file=sys.stderr)
    if failed:
        print(f"Failed slugs: {failed}", file=sys.stderr)


if __name__ == "__main__":
    main()
