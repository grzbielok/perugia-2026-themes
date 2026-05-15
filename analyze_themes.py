#!/usr/bin/env python3
"""
IJF26 theme analysis pipeline (Semafor-style).

Phases:
  1. Segment EN transcripts into statements (speaker-aware, time-windowed,
     with boilerplate filter for Q&A moderation phrases).
  2. Embed statements via OpenAI text-embedding-3-large (1024 dims). Cached.
  3. Cluster with HDBSCAN, project to 2D with UMAP for visualization.
  4. Label each cluster with Claude Haiku (label, description, is_substantive,
     key statement indices for quoting).
  5. Curate session-spanning themes with Claude Opus from substantive clusters.
  6. Write report.md, themes.json, clusters.html.

Env:
  OPENAI_API_KEY, ANTHROPIC_API_KEY (required)
  IJF_N_SESSIONS=10            number of sessions (0 = all EN)
  IJF_SEED=42                  random seed for sampling
  IJF_OUT_PREFIX=dryrun        output filename prefix
  IJF_HDBSCAN_METHOD=leaf      'leaf' for fine, 'eom' for coarser clusters
  IJF_HDBSCAN_MIN=5            min_cluster_size
  IJF_SKIP_LLM=0               set 1 to skip Claude labeling/curation
"""

import json
import os
import re
import sys
import time
import random
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
from openai import OpenAI
from anthropic import Anthropic

ROOT = Path(__file__).parent
SESSIONS_PATH = ROOT / "ijf26_sessions.json"

EMBED_MODEL = "text-embedding-3-large"
EMBED_DIMS = 1024
EMBED_BATCH = 100

LABEL_MODEL = "claude-haiku-4-5"
CURATE_MODEL = "claude-opus-4-5"  # falls nicht verfügbar, fallback unten

MAX_STATEMENT_SECONDS = 90
MIN_STATEMENT_WORDS = 25
MAX_STATEMENT_WORDS = 250


# ---------------- boilerplate filter ----------------

# Phrases typical of YouTube auto-caption moderation/Q&A boilerplate.
# Tested against Cluster 0 from the dryrun (false-positive cross-session cluster).
BOILERPLATE_PATTERNS = [
    r"who('?s| has| got)( the)? (microphone|mic)",
    r"tell us (your name|where you'?re from|a bit about)",
    r"(have we|do we|we) got? time (for|to take)( one| another| more)? question",
    r"we'?re (between you and|just before) lunch",
    r"let'?s (open up to|move to|take) questions",
    r"(any|more|other|next|another) questions?\??$",
    r"please (identify|introduce) yourself",
    r"thank you (so much )?for (joining|coming|being here|attending|listening|having me)",
    r"please join me in (welcoming|thanking)",
    r"(we have time for|time for) (one|a) (more|last|final) question",
    r"the (lady|gentleman|woman|man) in the (front|back|second|third|fourth) row",
    r"hand over to|pass (it |over to)|over to you",
    r"we'?re (running )?out of time",
    r"i think we'?re (almost |just )?out of time",
]
BOILERPLATE_RE = re.compile("|".join(BOILERPLATE_PATTERNS), re.IGNORECASE)


def is_boilerplate(text: str) -> bool:
    """Heuristic: short statement dominated by Q&A moderation phrases."""
    if len(text) < 400 and BOILERPLATE_RE.search(text):
        return True
    # Catch standalone moderation chatter even if longer
    matches = len(BOILERPLATE_RE.findall(text))
    if matches >= 2:
        return True
    return False


# ---------------- segmentation ----------------

LINE_RE = re.compile(r"^\[(\d+):(\d{2})\]\s*(.*)$")


def parse_transcript(text: str):
    for line in text.splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        mins, secs, raw = m.groups()
        start = int(mins) * 60 + int(secs)
        speaker_change = raw.lstrip().startswith(">>")
        clean = raw.lstrip().lstrip(">").strip()
        if clean:
            yield start, clean, speaker_change


def segment_statements(transcript: str, session: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], int]:
    statements: List[Dict[str, Any]] = []
    dropped_boilerplate = 0
    buf_text: List[str] = []
    buf_start = None
    buf_end = None

    def flush():
        nonlocal dropped_boilerplate
        if not buf_text or buf_start is None:
            return
        text = " ".join(buf_text).strip()
        words = text.split()
        if len(words) < MIN_STATEMENT_WORDS:
            return
        if len(words) > MAX_STATEMENT_WORDS:
            text = " ".join(words[:MAX_STATEMENT_WORDS]) + "…"
        if is_boilerplate(text):
            dropped_boilerplate += 1
            return
        statements.append({
            "session_slug": session["slug"],
            "session_title": session["title"],
            "session_url": session["url"],
            "notion_url": session.get("notion_url"),
            "video_id": session.get("video_id"),
            "session_speakers": [
                f"{sp['name']} ({sp['role']})" for sp in (session.get("speakers") or [])
            ],
            "session_description": (session.get("description") or "")[:1500],
            "start_sec": buf_start,
            "end_sec": buf_end,
            "text": text,
        })

    for start, raw, speaker_change in parse_transcript(transcript):
        if buf_start is None:
            buf_start = start
        elapsed = start - buf_start
        if (speaker_change and len(" ".join(buf_text).split()) >= MIN_STATEMENT_WORDS) \
                or elapsed >= MAX_STATEMENT_SECONDS:
            flush()
            buf_text = [raw]
            buf_start = start
            buf_end = start
        else:
            buf_text.append(raw)
            buf_end = start
    flush()
    return statements, dropped_boilerplate


# ---------------- embedding (with disk cache) ----------------

def statements_fingerprint(statements: List[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for s in statements:
        h.update(s["session_slug"].encode())
        h.update(str(s["start_sec"]).encode())
        h.update(s["text"].encode())
    return h.hexdigest()[:16]


def embed_statements(statements: List[Dict[str, Any]], cache_path: Path) -> np.ndarray:
    fp = statements_fingerprint(statements)
    cache_meta = cache_path.with_suffix(".meta.json")
    if cache_path.exists() and cache_meta.exists():
        meta = json.loads(cache_meta.read_text())
        if meta.get("fingerprint") == fp:
            arr = np.load(cache_path)
            if arr.shape[0] == len(statements):
                print(f"  cache hit: loaded {arr.shape} from {cache_path.name}", file=sys.stderr)
                return arr

    client = OpenAI()
    out = []
    n = len(statements)
    for i in range(0, n, EMBED_BATCH):
        chunk = statements[i:i + EMBED_BATCH]
        texts = [s["text"] for s in chunk]
        for attempt in range(3):
            try:
                resp = client.embeddings.create(model=EMBED_MODEL, input=texts, dimensions=EMBED_DIMS)
                vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
                out.append(vecs)
                break
            except Exception as e:
                if attempt == 2:
                    raise
                print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
                time.sleep(2 ** attempt)
        print(f"  embedded {min(i + EMBED_BATCH, n)}/{n}", file=sys.stderr)
    arr = np.vstack(out)
    np.save(cache_path, arr)
    cache_meta.write_text(json.dumps({"fingerprint": fp, "n": n, "model": EMBED_MODEL, "dims": EMBED_DIMS}))
    return arr


# ---------------- clustering ----------------

def cluster_statements(embeddings: np.ndarray, method: str = "leaf", min_size: int = 5):
    import hdbscan
    import umap

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = embeddings / norms

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_size,
        min_samples=2,
        metric="euclidean",
        cluster_selection_method=method,
    )
    labels = clusterer.fit_predict(normed)

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, metric="cosine", random_state=42)
    coords = reducer.fit_transform(embeddings)
    return labels, coords, normed


def rank_within_cluster(normed: np.ndarray, labels: np.ndarray, cluster_id: int, top_k: int = 15):
    idx = np.where(labels == cluster_id)[0]
    if len(idx) == 0:
        return []
    centroid = normed[idx].mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm < 1e-9:
        return [(int(i), 0.0) for i in idx[:top_k]]
    centroid = centroid / norm
    sims = normed[idx] @ centroid
    order = np.argsort(-sims)
    return [(int(idx[i]), float(sims[i])) for i in order[:top_k]]


# ---------------- Claude labeling ----------------

LABEL_PROMPT = """You are analyzing transcript statements from the International Journalism Festival 2026 (IJF26) in Perugia, clustered by semantic similarity.

Your task: for ONE cluster, decide whether it represents a substantive theme or boilerplate/noise, then label it.

A cluster is **substantive** if its statements share a real topic, argument, claim, or insight that a journalist would care about.

A cluster is **NOT substantive** if it's mostly:
- Q&A moderation ("who has the microphone", "tell us your name")
- Self-introductions ("I'm X, I'm chair of Y")
- Workshop housekeeping ("we'll cover three things today")
- Generic acknowledgments ("thank you for joining")

Return STRICT JSON only, no prose:
{{
  "label": "<5-10 word noun phrase>",
  "description": "<2-3 sentence summary of what this cluster is about, in concrete terms>",
  "is_substantive": true|false,
  "key_quote_indices": [<0-based indices of the 3 strongest verbatim quotes from the inputs, ordered best-first>]
}}

Cluster #{cluster_id} — {n_statements} statements from {n_sessions} session(s):
Sessions: {session_titles}

Statements (numbered):
{statements_block}
"""


def call_claude_json(client: Anthropic, model: str, prompt: str, max_tokens: int = 800, retries: int = 3) -> Dict:
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.content[0].text.strip()
            # extract first JSON object
            m = re.search(r"\{.*\}", text, re.S)
            if not m:
                raise ValueError(f"no JSON in response: {text[:200]}")
            return json.loads(m.group(0))
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"  Claude retry {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(2 ** attempt)


def label_cluster(client: Anthropic, cluster: Dict, statements: List[Dict]) -> Dict:
    """Add label/description/is_substantive/key_quote_indices to cluster dict."""
    top_indices = [s_idx for s_idx, _ in cluster["_ranked"][:12]]
    statements_block = "\n".join(
        f"[{i}] ({statements[idx]['session_title'][:60]}) {statements[idx]['text']}"
        for i, idx in enumerate(top_indices)
    )
    session_titles = ", ".join(set(statements[idx]['session_title'][:50] for idx in top_indices))
    prompt = LABEL_PROMPT.format(
        cluster_id=cluster["cluster_id"],
        n_statements=cluster["size"],
        n_sessions=cluster["session_count"],
        session_titles=session_titles,
        statements_block=statements_block,
    )
    result = call_claude_json(client, LABEL_MODEL, prompt)
    cluster["label"] = result.get("label", "")
    cluster["description"] = result.get("description", "")
    cluster["is_substantive"] = bool(result.get("is_substantive", True))
    # map relative quote indices back to global statement indices
    rel = result.get("key_quote_indices", [])
    cluster["key_quote_indices"] = [top_indices[i] for i in rel if 0 <= i < len(top_indices)]
    return cluster


# ---------------- Theme curation (Opus) ----------------

CURATE_PROMPT = """You are an editor synthesizing themes from the International Journalism Festival 2026 (IJF26) in Perugia. You have been given clusters of transcript statements that have already been labeled.

Your task: identify the 5–10 most important THEMES of the festival. A theme is a finding, tension, argument, or signal that emerges across multiple sessions OR within one session if it is exceptionally substantive.

For each theme:
- Give it a 6–12 word title that captures the SPECIFIC argument, not a generic topic.
- Write a 2–3 paragraph synthesis explaining what speakers are actually saying and where the tension or insight is. Cite cluster IDs.
- Pick the 3–5 strongest quote indices (cluster_id:quote_index format, where quote_index refers to the cluster's key_quote_indices list).

Cluster bad/generic titles like "AI in journalism" or "Press freedom challenges". Sharp titles like "AI scraping is breaking Wikipedia's economic model" or "Documentary-as-distribution: investigative outlets reach mainstream via film."

Return STRICT JSON only:
{{
  "themes": [
    {{
      "title": "...",
      "synthesis": "... (2-3 paragraphs)",
      "cluster_ids": [<int>, ...],
      "key_quotes": [{{"cluster_id": <int>, "quote_index": <int>}}, ...]
    }}
  ]
}}

Substantive clusters:
{clusters_block}
"""


SUMMARY_PROMPT = """You are summarizing one session from the International Journalism Festival 2026 (IJF26) in Perugia.

Session: {title}
Speakers: {speakers}
Description: {description}

Most central statements from this session (semantically ranked):
{statements_block}

Conference-wide themes this session contributes to:
{themes_block}

Write a concise English summary of this session that:
- States the central argument or thesis in 1 sentence
- Names 1-2 concrete claims, data points, or specific examples (with numbers/names where available)
- Optionally references the conference theme(s) the session connects to
- Total length: 3-5 sentences, max 800 characters

Return STRICT JSON, no prose outside:
{{
  "summary": "<3-5 sentences, max 800 chars>",
  "key_points": ["<short bullet>", "<short bullet>", "<short bullet>"]
}}
"""


def generate_session_summaries(client: Anthropic, sample, statements, labels, clusters, themes_json):
    """For each sampled session, generate a per-session summary via Haiku.
    Returns dict slug -> {summary, key_points}.
    """
    clusters_by_id = {c["cluster_id"]: c for c in clusters}
    # Map: theme title list per session_slug
    slug_to_themes: Dict[str, List[str]] = {}
    for theme in themes_json.get("themes", []) or []:
        title = theme.get("title", "")
        for cid in theme.get("cluster_ids", []) or []:
            c = clusters_by_id.get(cid)
            if c:
                for slug in c.get("sessions", []):
                    slug_to_themes.setdefault(slug, []).append(title)

    # Map: list of (idx, sim) per session_slug, ranked
    slug_to_ranked: Dict[str, List[Tuple[int, float]]] = {}
    for c in clusters:
        for idx, sim in c.get("_ranked", []):
            slug = statements[idx]["session_slug"]
            slug_to_ranked.setdefault(slug, []).append((idx, sim))
    for slug in slug_to_ranked:
        slug_to_ranked[slug].sort(key=lambda x: -x[1])

    # Fallback: if a session has no clustered statements, take first few
    slug_to_all_stmts: Dict[str, List[int]] = {}
    for i, s in enumerate(statements):
        slug_to_all_stmts.setdefault(s["session_slug"], []).append(i)

    out: Dict[str, Dict] = {}
    n = len(sample)
    for i, session in enumerate(sample, 1):
        slug = session["slug"]
        # pick top statements
        ranked = slug_to_ranked.get(slug, [])
        if ranked:
            top_idx = [idx for idx, _ in ranked[:5]]
        else:
            top_idx = slug_to_all_stmts.get(slug, [])[:5]

        if not top_idx:
            print(f"[{i}/{n}] {slug[:55]}: no statements, skip", file=sys.stderr)
            continue

        statements_block = "\n".join(f"- {statements[j]['text'][:350]}" for j in top_idx)
        speakers_str = ", ".join(
            f"{sp['name']} ({sp['role']})" for sp in (session.get("speakers") or [])
        ) or "(none listed)"
        themes_list = list(dict.fromkeys(slug_to_themes.get(slug, [])))  # dedup, keep order
        themes_block = "\n".join(f"- {t}" for t in themes_list) or "(none directly)"

        prompt = SUMMARY_PROMPT.format(
            title=session["title"],
            speakers=speakers_str,
            description=(session.get("description") or "")[:800],
            statements_block=statements_block,
            themes_block=themes_block,
        )
        print(f"[{i}/{n}] {slug[:55]}... ", end="", file=sys.stderr, flush=True)
        try:
            result = call_claude_json(client, LABEL_MODEL, prompt, max_tokens=500)
            out[slug] = {
                "summary": result.get("summary", "").strip(),
                "key_points": result.get("key_points", []),
                "themes": themes_list,
            }
            print("✓", file=sys.stderr)
        except Exception as e:
            print(f"FAIL: {e}", file=sys.stderr)
            out[slug] = {"summary": "", "key_points": [], "themes": themes_list}
    return out


def curate_themes(client: Anthropic, clusters: List[Dict], statements: List[Dict]) -> Dict:
    substantive = [c for c in clusters if c.get("is_substantive")]
    if not substantive:
        return {"themes": []}

    blocks = []
    for c in substantive:
        quotes = []
        for qi, gi in enumerate(c["key_quote_indices"][:5]):
            s = statements[gi]
            quotes.append(f"  quote[{qi}]: ({s['session_title'][:50]}) {s['text'][:300]}")
        blocks.append(
            f"Cluster {c['cluster_id']}: {c['label']}\n"
            f"  size={c['size']}, sessions={c['session_count']}\n"
            f"  description: {c['description']}\n"
            + "\n".join(quotes)
        )
    clusters_block = "\n\n".join(blocks)
    prompt = CURATE_PROMPT.format(clusters_block=clusters_block)

    # try Opus first, fall back to Sonnet then Haiku if model unavailable
    for model in [CURATE_MODEL, "claude-sonnet-4-5", LABEL_MODEL]:
        try:
            result = call_claude_json(client, model, prompt, max_tokens=4000)
            print(f"  curated with {model}", file=sys.stderr)
            return result
        except Exception as e:
            msg = str(e)
            if "model" in msg.lower() and ("not found" in msg.lower() or "invalid" in msg.lower()):
                print(f"  {model} unavailable, trying next...", file=sys.stderr)
                continue
            raise
    raise RuntimeError("no curation model available")


# ---------------- output ----------------

def build_clusters(statements, labels, normed) -> List[Dict[str, Any]]:
    unique = sorted(set(int(l) for l in labels if l >= 0))
    clusters = []
    for cid in unique:
        ranked = rank_within_cluster(normed, labels, cid, top_k=15)
        all_idx = np.where(labels == cid)[0].tolist()
        sessions_in_cluster = sorted(set(statements[i]["session_slug"] for i in all_idx))
        clusters.append({
            "cluster_id": cid,
            "size": len(all_idx),
            "session_count": len(sessions_in_cluster),
            "sessions": sessions_in_cluster,
            "_ranked": ranked,  # internal: indices into statements + similarities
        })
    return clusters


def write_html_plot(statements, labels, coords, out_path: Path, cluster_labels: Optional[Dict[int, str]] = None):
    import plotly.graph_objects as go
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
               "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78",
               "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#dbdb8d"]
    fig = go.Figure()
    cluster_labels = cluster_labels or {}
    for cid in sorted(set(int(l) for l in labels)):
        idx = np.where(labels == cid)[0]
        color = "#cccccc" if cid == -1 else palette[cid % len(palette)]
        if cid == -1:
            name = "noise"
        elif cid in cluster_labels:
            label = cluster_labels[cid]
            name = f"#{cid}: {label[:55]}{'…' if len(label) > 55 else ''}"
        else:
            name = f"cluster {cid}"
        cluster_label_full = cluster_labels.get(cid, "noise" if cid == -1 else f"cluster {cid}")
        hovertext = [
            f"<b>{cluster_label_full}</b><br>"
            f"<i>{statements[i]['session_title']}</i><br>"
            f"[{statements[i]['start_sec'] // 60}:{statements[i]['start_sec'] % 60:02d}] "
            f"{statements[i]['text'][:200]}"
            for i in idx
        ]
        fig.add_trace(go.Scatter(
            x=coords[idx, 0], y=coords[idx, 1], mode="markers",
            marker=dict(size=7, color=color, opacity=0.4 if cid == -1 else 0.85),
            name=name, text=hovertext, hoverinfo="text",
        ))
    fig.update_layout(
        title="IJF26 statement clusters (UMAP 2D)",
        width=1400, height=800,
        showlegend=True,
        legend=dict(font=dict(size=10), itemsizing="constant"),
    )
    fig.write_html(str(out_path))


def write_report(themes_json: Dict, clusters: List[Dict], statements: List[Dict], n_total: int, n_dropped: int, sample_titles: List[str], out_path: Path):
    lines = []
    lines.append("# IJF26 — Themen-Bericht\n")
    lines.append(f"**Sample:** {len(sample_titles)} Sessions · **Statements:** {n_total} · **Boilerplate gefiltert:** {n_dropped}\n")
    lines.append(f"**Cluster:** {len(clusters)} · **Substantive:** {sum(1 for c in clusters if c.get('is_substantive'))}\n")

    # Themes
    lines.append("\n## Top-Themen\n")
    cluster_by_id = {c["cluster_id"]: c for c in clusters}
    for i, theme in enumerate(themes_json.get("themes", []), 1):
        lines.append(f"### {i}. {theme['title']}")
        used_clusters = theme.get("cluster_ids", [])
        sess_set = set()
        for cid in used_clusters:
            c = cluster_by_id.get(cid)
            if c:
                sess_set.update(c["sessions"])
        lines.append(f"_{len(used_clusters)} Cluster · {len(sess_set)} Session(s)_\n")
        lines.append(theme["synthesis"])
        lines.append("\n**Belege:**\n")
        for kq in theme.get("key_quotes", []):
            cid = kq.get("cluster_id")
            qi = kq.get("quote_index", 0)
            c = cluster_by_id.get(cid)
            if not c:
                continue
            keys = c.get("key_quote_indices", [])
            if qi >= len(keys):
                continue
            stmt = statements[keys[qi]]
            ts = f"{stmt['start_sec'] // 60}:{stmt['start_sec'] % 60:02d}"
            speakers = "; ".join(stmt.get("session_speakers") or []) or "—"
            lines.append(f"> „{stmt['text']}\"")
            lines.append(f"> — *{stmt['session_title']}* [{ts}]")
            lines.append(f"> Speaker: {speakers}")
            if stmt.get("notion_url"):
                lines.append(f"> [Notion]({stmt['notion_url']}) · [Session]({stmt['session_url']})\n")
            else:
                lines.append(f"> [Session]({stmt['session_url']})\n")
        lines.append("")

    # All clusters appendix
    lines.append("\n## Anhang: alle Cluster\n")
    for c in sorted(clusters, key=lambda c: (-c.get("is_substantive", False), -c["session_count"], -c["size"])):
        marker = "✅" if c.get("is_substantive") else "✗"
        lines.append(f"### {marker} Cluster {c['cluster_id']}: {c.get('label','(unlabeled)')}")
        lines.append(f"- Statements: {c['size']} · Sessions: {c['session_count']}")
        lines.append(f"- Beschreibung: {c.get('description','—')}")
        lines.append(f"- Sessions: {', '.join(c['sessions'][:5])}{' …' if len(c['sessions'])>5 else ''}\n")

    out_path.write_text("\n".join(lines))


# ---------------- main ----------------

def main():
    n_sessions = int(os.environ.get("IJF_N_SESSIONS", "10"))
    seed = int(os.environ.get("IJF_SEED", "42"))
    out_prefix = os.environ.get("IJF_OUT_PREFIX", "dryrun")
    method = os.environ.get("IJF_HDBSCAN_METHOD", "leaf")
    min_size = int(os.environ.get("IJF_HDBSCAN_MIN", "5"))
    skip_llm = os.environ.get("IJF_SKIP_LLM", "0") == "1"

    sessions = json.loads(SESSIONS_PATH.read_text())
    en = [s for s in sessions if s.get("transcript") and s.get("transcript_lang") == "en"]
    print(f"EN sessions available: {len(en)}", file=sys.stderr)

    if n_sessions == 0 or n_sessions >= len(en):
        sample = en
    else:
        random.seed(seed)
        sample = random.sample(en, n_sessions)
    print(f"Sampled: {len(sample)} sessions (seed={seed})", file=sys.stderr)

    statements: List[Dict[str, Any]] = []
    total_dropped = 0
    for s in sample:
        seg, dropped = segment_statements(s["transcript"], s)
        statements.extend(seg)
        total_dropped += dropped
    print(f"Statements: {len(statements)} (dropped boilerplate: {total_dropped})", file=sys.stderr)

    print("\nEmbedding...", file=sys.stderr)
    cache_path = ROOT / f"{out_prefix}_embeddings.npy"
    emb = embed_statements(statements, cache_path)
    print(f"Embeddings: {emb.shape}", file=sys.stderr)

    print(f"\nClustering (method={method}, min_size={min_size})...", file=sys.stderr)
    labels, coords, normed = cluster_statements(emb, method=method, min_size=min_size)
    n_clusters = len(set(int(l) for l in labels if l >= 0))
    n_noise = int((labels == -1).sum())
    print(f"Clusters: {n_clusters}, noise: {n_noise}", file=sys.stderr)

    clusters = build_clusters(statements, labels, normed)

    if not skip_llm:
        print("\nLabeling clusters with Claude Haiku...", file=sys.stderr)
        client = Anthropic()
        for i, c in enumerate(clusters, 1):
            print(f"  [{i}/{len(clusters)}] cluster {c['cluster_id']} (size={c['size']})... ", end="", file=sys.stderr, flush=True)
            try:
                label_cluster(client, c, statements)
                marker = "✓" if c["is_substantive"] else "✗"
                print(f"{marker} {c['label']}", file=sys.stderr)
            except Exception as e:
                print(f"FAIL: {e}", file=sys.stderr)
                c["label"] = "(labeling failed)"
                c["is_substantive"] = False
                c["description"] = ""
                c["key_quote_indices"] = [s_idx for s_idx, _ in c["_ranked"][:3]]

        print("\nCurating themes with Claude...", file=sys.stderr)
        try:
            themes_json = curate_themes(client, clusters, statements)
            print(f"  themes: {len(themes_json.get('themes', []))}", file=sys.stderr)
        except Exception as e:
            print(f"  curation FAIL: {e}", file=sys.stderr)
            themes_json = {"themes": []}

        # Per-session summaries
        if os.environ.get("IJF_SUMMARIES", "1") == "1":
            print("\nGenerating per-session summaries...", file=sys.stderr)
            summaries = generate_session_summaries(client, sample, statements, labels, clusters, themes_json)
            # Persist to ijf26_sessions.json (only the sessions we processed)
            full_sessions = json.loads(SESSIONS_PATH.read_text())
            for s in full_sessions:
                if s["slug"] in summaries:
                    s["summary"] = summaries[s["slug"]]["summary"]
                    s["summary_key_points"] = summaries[s["slug"]]["key_points"]
                    s["summary_themes"] = summaries[s["slug"]]["themes"]
            SESSIONS_PATH.write_text(json.dumps(full_sessions, ensure_ascii=False, indent=2))
            print(f"  wrote {len(summaries)} summaries to {SESSIONS_PATH.name}", file=sys.stderr)
    else:
        themes_json = {"themes": []}

    # strip internal fields before serializing
    out_clusters = []
    for c in clusters:
        cc = {k: v for k, v in c.items() if not k.startswith("_")}
        cc["top_statements"] = [
            {**statements[i], "centroid_similarity": round(sim, 4)}
            for i, sim in c["_ranked"][:8]
        ]
        out_clusters.append(cc)

    out_json = ROOT / f"{out_prefix}_themes.json"
    out_html = ROOT / f"{out_prefix}_clusters.html"
    out_md = ROOT / f"{out_prefix}_report.md"

    out_json.write_text(json.dumps({
        "n_statements": len(statements),
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "n_dropped_boilerplate": total_dropped,
        "themes": themes_json.get("themes", []),
        "clusters": out_clusters,
    }, ensure_ascii=False, indent=2))
    cluster_labels_for_plot = {c["cluster_id"]: c.get("label", f"cluster {c['cluster_id']}") for c in clusters}
    write_html_plot(statements, labels, coords, out_html, cluster_labels=cluster_labels_for_plot)
    write_report(themes_json, out_clusters, statements, len(statements), total_dropped,
                 [s["title"] for s in sample], out_md)

    print(f"\nWrote {out_json}", file=sys.stderr)
    print(f"Wrote {out_html}", file=sys.stderr)
    print(f"Wrote {out_md}", file=sys.stderr)


if __name__ == "__main__":
    main()
