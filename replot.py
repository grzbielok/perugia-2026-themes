#!/usr/bin/env python3
"""Re-render the cluster HTML plot from cached embeddings + existing themes.json (no API calls)."""

import json
import os
import sys
from pathlib import Path

import numpy as np
from analyze_themes import (
    SESSIONS_PATH, ROOT, segment_statements, cluster_statements, write_html_plot,
)
import random

prefix = os.environ.get("IJF_OUT_PREFIX", "dryrun")
n_sessions = int(os.environ.get("IJF_N_SESSIONS", "10"))
seed = int(os.environ.get("IJF_SEED", "42"))
method = os.environ.get("IJF_HDBSCAN_METHOD", "leaf")
min_size = int(os.environ.get("IJF_HDBSCAN_MIN", "5"))

# Reproduce sample
sessions = json.loads(SESSIONS_PATH.read_text())
en = [s for s in sessions if s.get("transcript") and s.get("transcript_lang") == "en"]
if n_sessions == 0 or n_sessions >= len(en):
    sample = en
else:
    random.seed(seed)
    sample = random.sample(en, n_sessions)

statements = []
for s in sample:
    seg, _ = segment_statements(s["transcript"], s)
    statements.extend(seg)

# Load cached embeddings
emb = np.load(ROOT / f"{prefix}_embeddings.npy")
assert emb.shape[0] == len(statements), f"shape mismatch: emb={emb.shape}, stmts={len(statements)}"
print(f"Loaded {emb.shape} from cache", file=sys.stderr)

# Re-cluster (deterministic with seed in UMAP)
labels, coords, normed = cluster_statements(emb, method=method, min_size=min_size)

# Load existing labels
themes_path = ROOT / f"{prefix}_themes.json"
themes = json.loads(themes_path.read_text())
cluster_labels = {c["cluster_id"]: c.get("label", f"cluster {c['cluster_id']}") for c in themes["clusters"]}
print(f"Loaded {len(cluster_labels)} cluster labels", file=sys.stderr)

out_html = ROOT / f"{prefix}_clusters.html"
write_html_plot(statements, labels, coords, out_html, cluster_labels=cluster_labels)
print(f"Wrote {out_html}", file=sys.stderr)
