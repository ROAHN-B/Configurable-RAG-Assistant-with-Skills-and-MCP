import httpx, json, time

URL = "http://localhost:8000/chat/stream"
body = {"question": "What is RRF?", "collection": "demo-semantic"}

for run in range(3):
    t0 = time.perf_counter()
    first = {}
    n_tokens = 0
    with httpx.stream("POST", URL, json=body, timeout=60) as r:
        event = None
        for line in r.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
                first.setdefault(event, time.perf_counter() - t0)
                if event == "token":
                    n_tokens += 1
    total = time.perf_counter() - t0
    print(f"run {run+1}: " + ", ".join(f"{k} at {v:.2f}s" for k, v in first.items())
          + f", token events: {n_tokens}, total {total:.2f}s")