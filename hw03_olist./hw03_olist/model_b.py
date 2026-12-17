"""Модель B: LightGBM на признаках A и оперативных данных логистики."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from model_a import CAT, INPUTS

LIVE = ["platform_late_30d", "state_late_30d", "seller_backlog_14d", "seller_handling_days", "platform_orders_7d"]
COLUMNS = INPUTS + LIVE
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
              verbose=-1, seed=2026, num_threads=1)
ROUNDS = 200


def frame(d, categories):
    X = pd.DataFrame({c: d[c] for c in COLUMNS})
    for c in CAT:
        v = X[c].astype(str).where(X[c].astype(str).isin(categories[c]))
        X[c] = pd.Categorical(v, categories=categories[c])
    for c in COLUMNS:
        if c not in CAT:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X


def train(d, version):
    categories = {c: sorted(d[c].astype(str).unique().tolist()) for c in CAT}
    booster = lgb.train(PARAMS, lgb.Dataset(frame(d, categories), d.late), num_boost_round=ROUNDS)
    return {"booster": booster, "categories": categories, "version": version}


def save(model, prefix):
    model["booster"].save_model(prefix + ".txt")
    with open(prefix + ".json", "w") as f:
        json.dump({"categories": model["categories"], "version": model["version"], "params": PARAMS,
                   "rounds": ROUNDS, "columns": COLUMNS, "lightgbm": lgb.__version__}, f, ensure_ascii=False)


def load(prefix):
    with open(prefix + ".json") as f:
        meta = json.load(f)
    return {"booster": lgb.Booster(model_file=prefix + ".txt"), "categories": meta["categories"],
            "version": meta["version"], "meta": meta}


def predict(model, d):
    return model["booster"].predict(frame(d, model["categories"]), num_threads=1)
