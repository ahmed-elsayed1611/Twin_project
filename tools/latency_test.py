# 20 real /rag questions against the local container, paced under the 5/min rate limit.
import json
import statistics
import time
import urllib.request

QS = [
    "What is hybrid search?",
    "How does RRF merge rankings?",
    "What is a feature pipeline?",
    "What is ZenML used for?",
    "How is data crawled from LinkedIn?",
    "What is query expansion?",
    "What is self-query in RAG?",
    "What does reranking do?",
    "What is an embedding model?",
    "How are documents chunked?",
    "What is Qdrant?",
    "What is MongoDB used for here?",
    "What is the inference pipeline?",
    "What is LoRA?",
    "What is DPO?",
    "How is the LLM deployed on SageMaker?",
    "What is Opik used for?",
    "What is CI/CD in this project?",
    "How is RAG evaluated?",
    "What is the LLM Twin?",
]
times, codes = [], []
for i, q in enumerate(QS):
    t = time.time()
    try:
        req = urllib.request.Request(
            "http://localhost:8000/rag", json.dumps({"query": q}).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=300) as r:  # nosec B310: my own API's address
            codes.append(r.status)
    except urllib.error.HTTPError as e:
        codes.append(e.code)
    except Exception as e:
        codes.append(type(e).__name__)
    dt = time.time() - t
    times.append(dt)
    print(f"{i+1:2} {codes[-1]} {dt:6.1f}s {q}", flush=True)
    time.sleep(max(0, 13 - dt))  # stay under 5 requests a minute
ok = [t for t, c in zip(times, codes, strict=False) if c == 200]
if ok:
    q = statistics.quantiles(ok, n=20) if len(ok) >= 2 else [ok[0]] * 19
    print(
        f"OK {len(ok)}/{len(times)}  p50={statistics.median(ok):.1f}s  p95={q[18]:.1f}s  min={min(ok):.1f}s  max={max(ok):.1f}s"
    )
