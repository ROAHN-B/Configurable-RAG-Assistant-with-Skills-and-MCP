"""Latency and sanity check for a large collection.

Usage (API running):
    python scripts/scale_check.py 1300-page-scale-test
    python scripts/scale_check.py demo-semantic        # same questions are skipped; compare small vs large

For each question it prints: time to the `sources` event, time to the first `token`,
total time, whether the answer was refused, and the pages cited, so you can check them by eye.
"""
import json
import statistics
import sys
import time

import httpx

URL = "http://localhost:8000/chat/stream"
COLLECTION = sys.argv[1] if len(sys.argv) > 1 else "1300-page-scale-test"

ANSWERABLE = [
    "What is the default port number the PostgreSQL server listens on?",
    "What does the VACUUM command do?",
    "What is the default transaction isolation level?",
    "What does the initdb command do?",
    "What is the purpose of the pg_hba.conf file?",
    "What is the maximum length of an identifier in PostgreSQL?",
    "How does PostgreSQL use write-ahead logging?",
    "What is the default index type created by CREATE INDEX?",
    "What does the pg_dump utility do?",
    "What is multiversion concurrency control?",
]
UNANSWERABLE = [
    "What is the capital of Australia?",
    "How do I configure Kubernetes autoscaling?",
]


def ask(question: str) -> dict:
    t0 = time.perf_counter()
    marks, pages, refused, tokens = {}, [], None, 0
    with httpx.stream("POST", URL, json={"question": question, "collection": COLLECTION}, timeout=120) as r:
        event = None
        for line in r.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
                marks.setdefault(event, time.perf_counter() - t0)
                if event == "token":
                    tokens += 1
            elif line.startswith("data:") and event in ("sources", "done"):
                data = json.loads(line.split(":", 1)[1])
                if event == "sources":
                    pages = [f"{c.get('source')} p.{c.get('page')}" for c in data.get("citations", [])][:3]
                else:
                    refused = data.get("refused")
    return {
        "q": question, "sources": marks.get("sources"), "first_token": marks.get("token"),
        "total": time.perf_counter() - t0, "refused": refused, "top_pages": pages,
    }


rows = []
for q in ANSWERABLE + UNANSWERABLE:
    row = ask(q)
    rows.append(row)
    ft = f"{row['first_token']:.2f}s" if row["first_token"] else "-"
    print(f"sources {row['sources'] or 0:.2f}s  first token {ft}  total {row['total']:.2f}s  "
          f"refused={row['refused']}  {row['q'][:55]}\n      top: {row['top_pages']}")

totals = sorted(r["total"] for r in rows)
fts = sorted(r["first_token"] for r in rows if r["first_token"])
p95 = totals[min(len(totals) - 1, int(0.95 * len(totals)))]
print(f"\ncollection={COLLECTION}  questions={len(rows)}")
print(f"total      p50 {statistics.median(totals):.2f}s   p95 {p95:.2f}s")
if fts:
    print(f"first tok  p50 {statistics.median(fts):.2f}s   max {max(fts):.2f}s")
print(f"refused    {sum(1 for r in rows if r['refused'])} of {len(rows)} (expect the last {len(UNANSWERABLE)} to be refused)")