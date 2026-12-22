"""Measure p95 latency of /predict in-process (excludes network time)."""
import os, time
import numpy as np
from fastapi.testclient import TestClient
from api import app

os.environ.setdefault("API_KEY", "latency-test")
c = TestClient(app)
body, hdr = {"text": "Urgent: verify your password at http://example.com"}, {"X-API-Key": os.environ["API_KEY"]}
for _ in range(20):
    c.post("/predict", json=body, headers=hdr)
t = []
for _ in range(300):
    s = time.perf_counter(); c.post("/predict", json=body, headers=hdr); t.append((time.perf_counter() - s) * 1000)
print(f"p50 {np.percentile(t, 50):.1f} ms | p95 {np.percentile(t, 95):.1f} ms (n=300)")
