"""Модель B за HTTP API. Запуск: python -m uvicorn serve_b:app --port 8765"""
import json
import os
import random
import threading
import time
import uuid

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import model_b

ART = os.environ.get("B_ARTIFACTS", "artifacts")
JOURNAL = os.environ.get("B_SERVER_JOURNAL", "journal/b_server.jsonl")
FAIL_RATE = float(os.environ.get("B_FAIL_RATE", "0"))      # имитация сбоев внешнего сервиса
PRICE_PER_ROW = float(os.environ.get("B_PRICE", "0.03"))   # сценарная ставка, $ за решение

MODELS = {v: model_b.load(os.path.join(ART, f"model_b_{v}")) for v in ("tune", "prod")}
LOCK = threading.Lock()
RNG = random.Random(2026)
os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
app = FastAPI()


class Request(BaseModel):
    request_id: str | None = None
    model_version: str = "prod"
    rows: list[dict]


@app.get("/health")
def health():
    return {"status": "ok", "versions": {k: m["version"] for k, m in MODELS.items()}}


@app.post("/v1/score")
def score(req: Request):
    t0 = time.perf_counter()
    rid = req.request_id or uuid.uuid4().hex
    entry = {"ts": time.time(), "request_id": rid, "model_version": req.model_version,
             "rows": len(req.rows), "order_ids": [r.get("order_id") for r in req.rows]}
    if req.model_version not in MODELS:
        status, out = 400, None
    elif RNG.random() < FAIL_RATE:
        status, out = 503, None
    else:
        p = model_b.predict(MODELS[req.model_version], pd.DataFrame(req.rows))
        status, out = 200, [round(float(x), 6) for x in np.asarray(p)]
    entry.update(status=status, server_ms=round((time.perf_counter() - t0) * 1000, 3),
                 billed_rows=len(req.rows) if status == 200 else 0,
                 billed_usd=round(len(req.rows) * PRICE_PER_ROW, 6) if status == 200 else 0.0)
    with LOCK, open(JOURNAL, "a") as f:
        f.write(json.dumps(entry) + "\n")
    if status != 200:
        raise HTTPException(status_code=status, detail="model unavailable" if status == 503 else "unknown version")
    return {"request_id": rid, "model_version": MODELS[req.model_version]["version"], "scores": out,
            "server_ms": entry["server_ms"], "billed_rows": entry["billed_rows"], "billed_usd": entry["billed_usd"]}
