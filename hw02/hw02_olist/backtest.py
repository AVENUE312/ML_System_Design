"""Бэктест: на каждой дате переобучаем модель и правило ДЗ 1 на созревших метках и сравниваем расходы."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from olist_hw2 import BIN, BRL_PER_USD, CAT, FEATS, LOG, NUM, PRIOR, STRENGTH, to_2026

CHECK = 2500 / BRL_PER_USD * 1.7 / (42 * 4.33 * 60 * 0.8) * 5
P_FIX = 0.5
LATE_LIMIT = 0.08
SUPPORT_CALL = 6.3 * to_2026(2019) / BRL_PER_USD
LOST_REPEAT = 0.0235
M_GRID = np.geomspace(0.02, 1, 200)
START = pd.Timestamp("2017-01-01")
GAP = 60
TUNE_MONTHS = 4


def add_money(df):
    df = df.copy()
    df["L"] = SUPPORT_CALL + df.freight_2026 + LOST_REPEAT
    df["thr"] = CHECK / (P_FIX * df.L)
    return df


def order_cost(d, check):
    check = np.asarray(check, dtype=float)
    return CHECK * check + d.late.to_numpy() * d.L.to_numpy() * (1 - P_FIX * check)


def visible_late(d, check):
    return float(np.mean(d.late.to_numpy() * (1 - P_FIX * np.asarray(check, dtype=float))))


def _fill(X):
    return np.nan_to_num(np.asarray(X, dtype=float), nan=0.0)


def _fill_clip(X):
    return np.clip(_fill(X), 0, None)


def make_classifier():
    log_part = Pipeline([("fill", FunctionTransformer(_fill_clip)), ("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())])
    plain = Pipeline([("fill", FunctionTransformer(_fill)), ("scale", StandardScaler())])
    features = ColumnTransformer([("log", log_part, LOG), ("num", plain, [f for f in NUM if f not in LOG]),
                                  ("bin", "passthrough", BIN),
                                  ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT)])
    return Pipeline([("features", features), ("model", LogisticRegression(max_iter=2000))])


def fit_predict(train, test):
    """Вероятности модели и правила (доля опозданий по штату). Всё, включая список категорий, — только из train."""
    top = train.category.value_counts().index[:30]
    tr, te = (d.assign(cat=d.category.where(d.category.isin(top), "other"), pay_type=d.pay_type.fillna("unknown"))
              for d in (train, test))
    p_model = make_classifier().fit(tr[FEATS], tr.late).predict_proba(te[FEATS])[:, 1]
    g = train.groupby("customer_state").late.agg(["sum", "size"])
    rate = (g["sum"] + STRENGTH * PRIOR) / (g["size"] + STRENGTH)
    return p_model, test.customer_state.map(rate).fillna(PRIOR).to_numpy()


def tune_m(d, p):
    for m in M_GRID[::-1]:
        if visible_late(d, p > d.thr.to_numpy() * m) <= LATE_LIMIT:
            return float(m)
    return float(M_GRID[0])


def available(df, day, how="gap", gap=GAP):
    """Какие заказы можно брать в обучение на дату day.

    gap: решение принято раньше day − gap дней и обещанная дата прошла (основная схема);
    promise: обещанная дата прошла, без общего зазора; known: метка уже пришла (наивно)."""
    past = df[(df.t >= START) & (df.t < day)]
    if how == "known":
        return past[past.known_at < day]
    past = past[past.promise_passed <= day]
    return past[past.t < day - pd.Timedelta(days=gap)] if how == "gap" else past


def seller_folds(df, folds=5, seed=2026):
    """Продавец целиком попадает в одну часть."""
    sellers = np.sort(df.seller_id.unique())
    part = np.random.default_rng(seed).permutation(len(sellers)) % folds
    return df.seller_id.map(dict(zip(sellers, part))).to_numpy()


def walk_forward(df, months, how="gap", gap=GAP, new_sellers=False):
    """Прогноз каждого месяца моделью, обученной к его первому дню.

    new_sellers: в обучении нет ни одного заказа проверяемых продавцов."""
    df = df.assign(part=seller_folds(df) if new_sellers else 0)
    parts = []
    for month in months:
        day = month.to_timestamp()
        train, test = available(df, day, how, gap), df[df.month == month]
        for part, te in test.groupby("part"):
            tr = train[train.part != part] if new_sellers else train
            pm, pr = fit_predict(tr, te)
            parts.append(te.assign(p_model=pm, p_rule=pr, n_train=len(tr), train_late=tr.late.mean(), train_last_t=tr.t.max(),
                                   train_last_known=tr.known_at.max(), train_last_promise=tr.promise_passed.max()))
    return pd.concat(parts)


def apply_threshold(test, m):
    test = test.copy()
    for name in ("model", "rule"):
        test[f"m_{name}"] = m[name]
        test[f"check_{name}"] = (test[f"p_{name}"] > test.thr * m[name]).astype(int)
        test[f"cost_{name}"] = order_cost(test, test[f"check_{name}"])
    return test.assign(diff=test.cost_model - test.cost_rule)


def decide(scored, dates, how="gap", gap=GAP):
    """На каждой дате подбирает m по созревшим прогнозам прошлых месяцев и применяет к следующему месяцу."""
    out = []
    for month in dates:
        tune = available(scored[scored.month >= month - TUNE_MONTHS], month.to_timestamp(), how, gap)
        for part, test in scored[scored.month == month].groupby("part"):
            past = tune[tune.part != part] if scored.part.nunique() > 1 else tune
            m = {name: tune_m(past, past[f"p_{name}"].to_numpy()) for name in ("model", "rule")}
            out.append(apply_threshold(test, m).assign(n_tune=len(past)))
    return pd.concat(out)


def cluster_ci(diff, groups, reps=2000, seed=2026):
    """Средняя разница на 1 000 заказов и 95% интервал: вес Пуассона один на всю группу."""
    codes, uniq = pd.factorize(pd.Series(np.asarray(groups)))
    s = np.bincount(codes, weights=np.asarray(diff, dtype=float))
    n = np.bincount(codes).astype(float)
    w = np.random.default_rng(seed).poisson(1.0, (reps, len(uniq)))
    draws = 1000 * (w @ s) / np.maximum(w @ n, 1)
    return 1000 * s.sum() / n.sum(), *np.quantile(draws, [0.025, 0.975])


def random_split(df, scored, dates, folds=5, seed=2026):
    """Те же тестовые заказы, но обучение — случайная выборка того же размера из всех месяцев, включая будущие."""
    rng = np.random.default_rng(seed)
    pool = df[(df.t >= START) & (df.month <= dates[-1])].reset_index(drop=True)
    fold = rng.integers(0, folds, len(pool))
    oof = {name: np.empty(len(pool)) for name in ("model", "rule")}
    for f in range(folds):
        test = fold == f
        oof["model"][test], oof["rule"][test] = fit_predict(pool[~test], pool[test])
    out = []
    for month in dates:
        size = int(scored.loc[scored.month == month, "n_train"].iloc[0])
        for f in range(folds):
            rows = np.flatnonzero((pool.month == month).to_numpy() & (fold == f))
            others = np.flatnonzero(fold != f)
            pm, pr = fit_predict(pool.iloc[rng.choice(others, min(size, len(others)), replace=False)], pool.iloc[rows])
            out.append(pool.iloc[rows].assign(p_model=pm, p_rule=pr, fold=f))
    out = pd.concat(out)
    m = {name: out.fold.map({f: tune_m(pool[fold != f], oof[name][fold != f]) for f in range(folds)}) for name in ("model", "rule")}
    return apply_threshold(out, m)
