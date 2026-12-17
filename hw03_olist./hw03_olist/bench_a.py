"""Замер модели A на одном устройстве. Один и тот же скрипт запускается на CPU и на Kaggle T4.

python bench_a.py --device cpu  --out measurements/a_cpu.json  --preds responses/a_cpu_control.csv
python bench_a.py --device cuda --out measurements/a_t4.json   --preds responses/a_t4_control.csv
"""
import time

T_START = time.perf_counter()

import argparse
import json
import os
import platform
import resource
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_a import INPUTS, MLP, Prep


def pct(a, q):
    return float(np.percentile(a, q))


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def mem_total_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 ** 2, 1)
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--inputs", default="inputs/control_inputs.csv")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--quant", default="none", choices=["none", "int8"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--preds", default=None)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    device = a.device
    meta = json.load(open(os.path.join(a.art, "model_a_meta.json")))
    prep = Prep.load(os.path.join(a.art, "prep_a.json"))
    model = MLP(prep.dim, hidden=tuple(meta["hidden"]))
    model.load_state_dict(torch.load(os.path.join(a.art, "model_a.pt"), map_location="cpu"))
    model.eval()
    if a.quant == "int8":
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    model.to(device)
    k = meta["decision"]

    def decide(record_cols, n):
        x = prep.transform(record_cols)
        xb = torch.from_numpy(x).to(device, non_blocking=False)
        with torch.inference_mode():
            p = torch.sigmoid(model(xb)).float().cpu().numpy()
        loss = k["late_mult"] * (k["sac"] + k["refund"] * np.asarray(record_cols["freight_2026"], dtype=float) + k["repeat"])
        thr = k["m"] * k["check_cost"] / (k["p_fix"] * loss)
        return p, p > thr

    data = pd.read_csv(a.inputs)
    cols = {c: data[c].tolist() for c in INPUTS + ["freight_2026"]}
    one = {c: [v[0]] for c, v in cols.items()}
    sync(device)
    decide(one, 1)
    sync(device)
    cold_ms = (time.perf_counter() - T_START) * 1000

    sample = data.sample(min(a.n, len(data)), random_state=2026)
    records = [{c: [r[c]] for c in INPUTS + ["freight_2026"]} for r in sample.to_dict("records")]
    for r in records[:50]:
        decide(r, 1)

    single = []
    for _ in range(a.passes):
        lat = []
        sync(device)
        w0 = time.perf_counter()
        for r in records:
            t0 = time.perf_counter()
            decide(r, 1)
            sync(device)
            lat.append((time.perf_counter() - t0) * 1000)
        wall = time.perf_counter() - w0
        single.append({"n": len(lat), "ok": len(lat), "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95),
                       "decisions_per_s": len(lat) / wall})

    batched = []
    n_all = len(data)
    for _ in range(a.passes):
        lat = []
        sync(device)
        w0 = time.perf_counter()
        for i in range(0, n_all, a.batch):
            part = {c: v[i:i + a.batch] for c, v in cols.items()}
            t0 = time.perf_counter()
            decide(part, len(part["freight_2026"]))
            sync(device)
            lat.append((time.perf_counter() - t0) * 1000)
        wall = time.perf_counter() - w0
        batched.append({"n_rows": n_all, "n_batches": len(lat), "batch": a.batch, "p50_batch_ms": pct(lat, 50),
                        "p95_batch_ms": pct(lat, 95), "decisions_per_s": n_all / wall})

    if a.preds:
        p, d = decide(cols, n_all)
        os.makedirs(os.path.dirname(a.preds) or ".", exist_ok=True)
        pd.DataFrame({"order_id": data.order_id, "p": p, "check": d.astype(int)}).to_csv(a.preds, index=False)

    info = {"device": device, "quant": a.quant, "threads": a.threads, "cpu": cpu_name(), "cpu_count": os.cpu_count(),
            "mem_total_gb": mem_total_gb(), "python": sys.version.split()[0], "torch": torch.__version__,
            "numpy": np.__version__, "weights_device": str(next(model.parameters()).device) if a.quant == "none" else "cpu (int8)",
            "model_version": meta["version"], "cold_start_ms": cold_ms, "single": single, "batched": batched,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    if device.startswith("cuda"):
        idx = torch.device(device).index or 0
        info.update(gpu=torch.cuda.get_device_name(idx), gpu_index=idx,
                    input_device=str(torch.zeros(1).to(device).device),
                    gpu_peak_mem_mb=torch.cuda.max_memory_allocated(idx) / 1024 ** 2)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(info, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"cold_start_ms": round(cold_ms), "single_p50_ms": round(single[-1]["p50_ms"], 3),
                      "batch_dps": round(batched[-1]["decisions_per_s"])}))


if __name__ == "__main__":
    main()
