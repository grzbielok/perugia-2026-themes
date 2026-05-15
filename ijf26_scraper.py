#!/usr/bin/env python3
"""
IJF 2026 Session Scraper
Fetches YouTube video IDs and transcripts for all sessions.
"""

import urllib.request
import re
import json
import time
import sys
import warnings
warnings.filterwarnings('ignore')

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound, VideoUnavailable

HEADERS = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'}

def fetch_html(url, retries=3):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            return urllib.request.urlopen(req, timeout=15).read().decode('utf-8', errors='replace')
        except Exception as e:
            if i < retries - 1:
                time.sleep(2)
            else:
                return None

def get_all_session_urls():
    html = fetch_html('https://www.journalismfestival.com/programme/')
    if not html:
        return []
    urls = re.findall(r'href="(https://www\.journalismfestival\.com/programme/2026/[^"]+)"', html)
    return sorted(set(urls))

def extract_video_id(html):
    if not html:
        return None
    # Look for YouTube embed URLs
    patterns = [
        r'youtube\.com/embed/([a-zA-Z0-9_-]{11})',
        r'youtube\.com/watch\?v=([a-zA-Z0-9_-]{11})',
        r'youtu\.be/([a-zA-Z0-9_-]{11})',
        r'"videoId"\s*:\s*"([a-zA-Z0-9_-]{11})"',
        r'data-video-id="([a-zA-Z0-9_-]{11})"',
    ]
    for pattern in patterns:
        match = re.search(pattern, html)
        if match:
            return match.group(1)
    return None

def extract_title(html):
    if not html:
        return None
    # Try og:title first
    m = re.search(r'<meta property="og:title" content="([^"]+)"', html)
    if m:
        title = m.group(1).strip()
        # Remove site suffix like " – – International Journalism Festival"
        title = re.sub(r'\s*[–—-]+\s*International Journalism Festival.*$', '', title).strip()
        return title
    # Fallback: h1
    m = re.search(r'<h1[^>]*>([^<]+)</h1>', html)
    if m:
        return m.group(1).strip()
    return None

def get_transcript(video_id, languages=('en', 'it', 'de', 'fr', 'es')):
    api = YouTubeTranscriptApi()
    for lang in languages:
        try:
            transcript = api.fetch(video_id, languages=[lang])
            entries = []
            for s in transcript.snippets:
                mins = int(s.start) // 60
                secs = int(s.start) % 60
                entries.append(f"[{mins}:{secs:02d}] {s.text}")
            return '\n'.join(entries), lang
        except Exception:
            continue
    # Try any available language
    try:
        transcript = api.fetch(video_id)
        entries = []
        for s in transcript.snippets:
            mins = int(s.start) // 60
            secs = int(s.start) % 60
            entries.append(f"[{mins}:{secs:02d}] {s.text}")
        return '\n'.join(entries), 'auto'
    except Exception as e:
        return None, str(e)

def main():
    output_file = '/Users/grzbielokd/Documents/Coding/Claude Code/Extra/ijf26_sessions.json'

    # Load existing progress if any
    try:
        with open(output_file) as f:
            results = json.load(f)
        processed_urls = {r['url'] for r in results}
        print(f"Resuming: {len(processed_urls)} already processed")
    except:
        results = []
        processed_urls = set()

    urls = get_all_session_urls()
    print(f"Total sessions: {len(urls)}")

    for i, url in enumerate(urls):
        if url in processed_urls:
            continue

        slug = url.split('/')[-1]
        print(f"[{i+1}/{len(urls)}] {slug}", end=' ... ', flush=True)

        html = fetch_html(url)
        title = extract_title(html)
        video_id = extract_video_id(html)

        entry = {
            'url': url,
            'slug': slug,
            'title': title,
            'video_id': video_id,
            'transcript': None,
            'transcript_lang': None,
            'error': None,
        }

        if video_id:
            transcript_text, lang = get_transcript(video_id)
            if transcript_text:
                entry['transcript'] = transcript_text
                entry['transcript_lang'] = lang
                print(f"✓ video={video_id} lang={lang} lines={len(transcript_text.splitlines())}")
            else:
                entry['error'] = f"no transcript: {lang}"
                print(f"✗ video={video_id} no transcript ({lang})")
        else:
            entry['error'] = 'no video found'
            print(f"— no video")

        results.append(entry)
        processed_urls.add(url)

        # Save progress after each entry
        with open(output_file, 'w') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        time.sleep(0.5)

    # Summary
    with_video = [r for r in results if r['video_id']]
    with_transcript = [r for r in results if r['transcript']]
    print(f"\n=== DONE ===")
    print(f"Total: {len(results)}, With video: {len(with_video)}, With transcript: {len(with_transcript)}")

if __name__ == '__main__':
    main()
