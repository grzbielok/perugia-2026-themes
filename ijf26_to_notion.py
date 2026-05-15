#!/usr/bin/env python3
"""
IJF 2026 → Notion pipeline  (robust anti-block edition)

Strategy to avoid YouTube IP blocks:
  - 60 s base delay + random jitter ±20 s between every transcript request
  - On IP block: exponential backoff, retry same video (waits: 5 → 10 → 20 min)
  - After every 8 successful transcript fetches: 5 min cooldown break
  - Progress saved after each entry → safe to interrupt & resume any time
"""

import os, urllib.request, re, json, time, random, subprocess
import warnings; warnings.filterwarnings("ignore")
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound, VideoUnavailable

# ── Config ────────────────────────────────────────────────────────────────────
NOTION_TOKEN   = os.environ.get("NOTION_TOKEN", "")
if not NOTION_TOKEN:
    raise SystemExit("NOTION_TOKEN env var not set. Add to ~/.zshenv: export NOTION_TOKEN=ntn_...")
NOTION_PARENT  = os.environ.get("NOTION_PARENT", "34a3010b07438049a74ddd8c14172098")
PROGRESS_FILE  = "/Users/grzbielokd/Documents/Coding/Claude Code/Extra/ijf26_sessions.json"

BASE_DELAY     = 60    # base seconds between transcript requests
JITTER         = 20    # ± random seconds added to each delay
BATCH_SIZE     = 8     # successful fetches before a long break
BATCH_BREAK    = 300   # 5-minute cooldown after each batch
BACKOFF_STEPS  = [300, 600, 1200]  # retry waits on IP block: 5 / 10 / 20 min

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
           "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"}

# ── Utilities ─────────────────────────────────────────────────────────────────
def jitter_sleep(base=BASE_DELAY):
    t = base + random.uniform(-JITTER, JITTER)
    t = max(t, 10)
    print(f"   ⏱  pause {t:.0f}s …", flush=True)
    time.sleep(t)

def fetch_html(url, retries=3):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            return urllib.request.urlopen(req, timeout=15).read().decode("utf-8", errors="replace")
        except Exception:
            if i < retries - 1: time.sleep(3)
    return None

def get_all_session_urls():
    html = fetch_html("https://www.journalismfestival.com/programme/")
    if not html: return []
    urls = re.findall(r'href="(https://www\.journalismfestival\.com/programme/2026/[^"]+)"', html)
    return sorted(set(urls))

def extract_video_id(html):
    if not html: return None
    for pat in [
        r'youtube\.com/embed/([a-zA-Z0-9_-]{11})',
        r'youtube\.com/watch\?v=([a-zA-Z0-9_-]{11})',
        r'youtu\.be/([a-zA-Z0-9_-]{11})',
        r'"videoId"\s*:\s*"([a-zA-Z0-9_-]{11})"',
    ]:
        m = re.search(pat, html)
        if m: return m.group(1)
    return None

def extract_title(html):
    if not html: return None
    m = re.search(r'<meta property="og:title" content="([^"]+)"', html)
    if m:
        t = m.group(1).strip()
        return re.sub(r'\s*[–—-]+\s*International Journalism Festival.*$', '', t).strip()
    m = re.search(r'<h1[^>]*>([^<]+)</h1>', html)
    return m.group(1).strip() if m else None

def is_ip_block(err_str):
    s = err_str.lower()
    return "blocking" in s or "ip" in s or "429" in s or "too many" in s

def get_transcript_with_backoff(video_id):
    """Try to get transcript; on IP block use exponential backoff and retry."""
    api = YouTubeTranscriptApi()
    attempt = 0

    while True:
        try:
            # Try preferred languages first, then fall back to any
            for lang in ("en", "it", "de", "fr", "es"):
                try:
                    t = api.fetch(video_id, languages=[lang])
                    lines = [f"[{int(s.start)//60}:{int(s.start)%60:02d}] {s.text}"
                             for s in t.snippets]
                    return "\n".join(lines), lang
                except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable):
                    continue
                except Exception as e:
                    if is_ip_block(str(e)):
                        raise  # bubble up to outer handler
                    continue

            # Try any available language
            t = api.fetch(video_id)
            lines = [f"[{int(s.start)//60}:{int(s.start)%60:02d}] {s.text}"
                     for s in t.snippets]
            return "\n".join(lines), "auto"

        except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable) as e:
            return None, f"not available: {type(e).__name__}"

        except Exception as e:
            err = str(e)
            if is_ip_block(err) and attempt < len(BACKOFF_STEPS):
                wait = BACKOFF_STEPS[attempt]
                print(f"\n   ⛔ IP-Block! Versuch {attempt+1}/{len(BACKOFF_STEPS)} "
                      f"– warte {wait//60} Min. …", flush=True)
                time.sleep(wait)
                attempt += 1
                api = YouTubeTranscriptApi()  # fresh instance after wait
            else:
                return None, err[:120]

def generate_summary(transcript_text, title):
    prompt = (
        "Task: Summarize the following content in up to 10 bullet points with timestamp "
        "if it's a transcript. in German.\n\n"
        f"Title: {title}\n\n"
        f"Transcript (first 6000 chars):\n{transcript_text[:6000]}"
    )
    result = subprocess.run(
        ["claude", "--print", "--model", "claude-haiku-4-5-20251001"],
        input=prompt, capture_output=True, text=True, timeout=90
    )
    return (result.stdout.strip()
            if result.returncode == 0
            else f"(Zusammenfassung nicht verfügbar: {result.stderr[:100]})")

def notion_create_page(title, summary, transcript, session_url, video_id):
    notion_title = f"{title} - Perugia 2026"

    def para_blocks(text):
        return [
            {"object": "block", "type": "paragraph",
             "paragraph": {"rich_text": [{"type": "text",
                                          "text": {"content": text[i:i+1990]}}]}}
            for i in range(0, len(text), 1990)
        ]

    children = (
        [{"object": "block", "type": "heading_2",
          "heading_2": {"rich_text": [{"type": "text",
                                       "text": {"content": "Zusammenfassung"}}]}}]
        + para_blocks(summary)
        + [{"object": "block", "type": "divider", "divider": {}},
           {"object": "block", "type": "heading_2",
            "heading_2": {"rich_text": [{"type": "text",
                                         "text": {"content": "Transkript"}}]}}]
        + para_blocks(transcript or "(kein Transkript)")
        + [{"object": "block", "type": "divider", "divider": {}},
           {"object": "block", "type": "paragraph",
            "paragraph": {"rich_text": [
                {"type": "text", "text": {"content": "Quelle: "},
                 "annotations": {"bold": True}},
                {"type": "text", "text": {"content": session_url,
                                          "link": {"url": session_url}}},
                {"type": "text", "text": {"content":
                    f"  |  https://youtu.be/{video_id}" if video_id else ""}}
            ]}}]
    )

    payload = json.dumps({
        "parent":     {"type": "page_id", "page_id": NOTION_PARENT},
        "properties": {"title": {"title": [{"type": "text",
                                            "text": {"content": notion_title}}]}},
        "children":   children[:100]
    }).encode()

    req = urllib.request.Request(
        "https://api.notion.com/v1/pages", data=payload,
        headers={"Authorization": f"Bearer {NOTION_TOKEN}",
                 "Notion-Version": "2022-06-28",
                 "Content-Type": "application/json"},
        method="POST"
    )
    resp = json.loads(urllib.request.urlopen(req).read())
    return resp.get("url", resp.get("id", "?"))

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Load progress
    try:
        with open(PROGRESS_FILE) as f:
            results = json.load(f)
        processed = {r["url"]: r for r in results}
        already_notion = sum(1 for r in results if r.get("notion_url"))
        print(f"Resuming: {len(processed)} processed, {already_notion} in Notion")
    except Exception:
        processed = {}

    all_urls = get_all_session_urls()
    print(f"Total sessions: {len(all_urls)}\n")

    stats = dict(notion_created=0, transcript_ok=0,
                 no_video=0, no_transcript=0, errors=0)
    batch_count = 0  # successful transcript fetches since last batch break

    for i, url in enumerate(all_urls):
        slug = url.split("/")[-1]
        existing = processed.get(url, {})

        # Already fully done → skip
        if existing.get("notion_url"):
            print(f"[{i+1}/{len(all_urls)}] ✓ skip: {slug[:60]}")
            continue

        print(f"\n[{i+1}/{len(all_urls)}] {slug}", flush=True)

        # Fetch page metadata if new
        if url not in processed:
            html = fetch_html(url)
            entry = {
                "url": url, "slug": slug,
                "title":       extract_title(html),
                "video_id":    extract_video_id(html),
                "transcript":  None, "transcript_lang": None,
                "error":       None, "notion_url":       None,
            }
        else:
            entry = dict(existing)

        video_id = entry.get("video_id")

        if not video_id:
            print("   → kein Video")
            stats["no_video"] += 1

        elif not entry.get("transcript"):
            # Fetch transcript with backoff
            transcript, lang = get_transcript_with_backoff(video_id)

            if transcript:
                entry["transcript"]      = transcript
                entry["transcript_lang"] = lang
                lines = len(transcript.splitlines())
                print(f"   → Transkript OK  lang={lang}  {lines} Zeilen")
                stats["transcript_ok"] += 1
                batch_count += 1

                # Batch break every N successful fetches
                if batch_count >= BATCH_SIZE:
                    print(f"\n   🔄 Batch-Pause {BATCH_BREAK//60} Min. …", flush=True)
                    time.sleep(BATCH_BREAK)
                    batch_count = 0
                else:
                    jitter_sleep(BASE_DELAY)

            else:
                entry["error"] = lang  # stores error message
                print(f"   → kein Transkript: {lang[:80]}")
                stats["no_transcript"] += 1
                # Short pause even on failure to avoid hammering
                time.sleep(random.uniform(5, 15))

        # Create Notion page if transcript available
        if entry.get("transcript") and not entry.get("notion_url"):
            title = entry.get("title") or slug.replace("-", " ").title()
            try:
                print("   → generiere Zusammenfassung …", flush=True)
                summary = generate_summary(entry["transcript"], title)
                notion_url = notion_create_page(
                    title, summary, entry["transcript"], url, video_id)
                entry["notion_url"] = notion_url
                entry["summary"]    = summary
                print(f"   → ✅ Notion-Seite angelegt")
                stats["notion_created"] += 1
            except Exception as e:
                print(f"   → ✗ Notion-Fehler: {e}")
                stats["errors"] += 1

        # Persist progress
        processed[url] = entry
        with open(PROGRESS_FILE, "w") as f:
            json.dump(list(processed.values()), f, ensure_ascii=False, indent=2)

    # Summary
    print(f"\n{'='*50}")
    print(f"FERTIG")
    print(f"  Notion-Seiten erstellt : {stats['notion_created']}")
    print(f"  Neue Transkripte       : {stats['transcript_ok']}")
    print(f"  Kein Video             : {stats['no_video']}")
    print(f"  Kein Transkript        : {stats['no_transcript']}")
    print(f"  Fehler                 : {stats['errors']}")

if __name__ == "__main__":
    main()
