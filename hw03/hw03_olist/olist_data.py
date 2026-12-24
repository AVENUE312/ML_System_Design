"""Данные Olist, метка «опоздал», признаки и цены — как в ДЗ 1, плюс оперативные признаки для модели B."""
import hashlib
import os
import urllib.request
import warnings

import numpy as np
import pandas as pd

SEED = 2026
BRL_PER_USD = 5.54
IPCA = {2017: 0.0295, 2018: 0.0375, 2019: 0.0431, 2020: 0.0452, 2021: 0.1006,
        2022: 0.0579, 2023: 0.0462, 2024: 0.0483, 2025: 0.0426}
IPCA_2026 = 0.0410
BASE = {"salary_brl": 2500, "overhead": 1.7, "hours": 42, "productive": 0.80, "check_min": 5,
        "sac_brl_2019": 6.3, "contacts": 1.0, "refund": 1.0, "take_rate": 0.20, "p_fix": 0.5, "late_mult": 1.0}
LATE_LIMIT = 0.08
PRIOR, STRENGTH = 0.07, 10

DATA_DIR = os.environ.get("OLIST_DATA", "data")
BASE_URL = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/"
FILES = {
    "olist_orders_dataset":         (99441,   "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf"),
    "olist_order_items_dataset":    (112650,  "4f6abdbbc94036d0df4a76fa0520c072e31a40119d70f7f370fba1e2285d2bcb"),
    "olist_customers_dataset":      (99441,   "c26c17f59f3027a6a0dbeb8f1fa373c38f3323ecc84f225a8f4820e5bb288df8"),
    "olist_sellers_dataset":        (3095,    "31eb9bd50d684526a78f2389413ce61841e97692de7b828fe7d956b534586312"),
    "olist_products_dataset":       (32951,   "3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc"),
    "olist_order_payments_dataset": (103886,  "61674868ed7b872aac3dcd95bf774448a88f6426b183f21be55f75af021ffdec"),
    "olist_geolocation_dataset":    (1000163, "b514f6fc991b9566aeba02aa5d67e2c3630f034b60a0e05aa0d082a3b66d88d6"),
    "olist_order_reviews_dataset":  (99224,   "012b61c7593e34f51fa614efdf802b9c7056ce6aae5307ddb93236e7cfc797d7"),
}

NUM = ["promise_days", "approve_hours", "price", "freight", "weight", "volume", "dist_km",
       "n_items", "installments", "seller_late_rate", "log_seller_done"]
LOG = ["approve_hours", "price", "freight", "weight", "volume", "dist_km"]
BIN = ["same_state", "n_sellers"]
CAT = ["customer_state", "seller_state", "cat", "pay_type", "weekday"]
FEATS = NUM + BIN + CAT
LIVE = ["platform_late_30d", "state_late_30d", "seller_backlog_14d", "seller_handling_days", "platform_orders_7d"]


def to_2026(year):
    factor = 1 + IPCA_2026
    for y in range(year + 1, 2026):
        factor *= 1 + IPCA[y]
    return factor


def minute_cost(P=BASE):
    return P["salary_brl"] / BRL_PER_USD * P["overhead"] / (P["hours"] * 4.33 * 60 * P["productive"])


def check_cost(P=BASE):
    return minute_cost(P) * P["check_min"]


def load_table(name, verbose=True):
    path = os.path.join(DATA_DIR, name + ".csv")
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        urllib.request.urlretrieve(BASE_URL + name + ".csv", path)
    rows, sha = FILES[name]
    table = pd.read_csv(path)
    if len(table) != rows:
        raise ValueError(f"{name}: {len(table)} строк вместо {rows}")
    if hashlib.sha256(open(path, "rb").read()).hexdigest() != sha:
        warnings.warn(f"{name}: контрольная сумма не совпала (число строк верное)")
    return table


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat2 - lat1) / 2) ** 2
                                        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2))


def rolling_known_rate(df, key=None, days=30, strength=50):
    """Доля опозданий за последние `days` дней по исходам, известным строго до момента решения."""
    cols = ["known_at", "late"] + ([key] if key else [])
    ev = df[cols].sort_values("known_at")
    parts = []
    for k, g in (ev.groupby(key) if key else [(None, ev)]):
        r = g.set_index("known_at").late.rolling(f"{days}D").agg(["sum", "count"])
        r = r[~r.index.duplicated(keep="last")].reset_index().rename(columns={"known_at": "t"})
        if key:
            r[key] = k
        parts.append(r)
    roll = pd.concat(parts).sort_values("t")
    q = df[["order_id", "t"] + ([key] if key else [])].sort_values("t")
    out = pd.merge_asof(q, roll, on="t", by=key, allow_exact_matches=False)
    rate = (out["sum"].fillna(0) + strength * PRIOR) / (out["count"].fillna(0) + strength)
    return pd.Series(rate.to_numpy(), index=out.order_id.to_numpy())


def seller_backlog(df, days=14):
    """Сколько заказов продавца одобрено за `days` дней до момента решения и ещё не передано перевозчику."""
    out = pd.Series(0.0, index=df.order_id.to_numpy())
    win = np.timedelta64(days, "D")
    for _, g in df.groupby("seller_id"):
        if len(g) < 2:
            continue
        t = g.t.to_numpy()
        c = g.order_delivered_carrier_date.to_numpy()
        c = np.where(pd.isna(c), np.datetime64("2100-01-01"), c).astype("datetime64[ns]")
        order = np.argsort(t)
        t, c, ids = t[order], c[order], g.order_id.to_numpy()[order]
        lo = np.searchsorted(t, t - win, side="left")
        res = np.empty(len(t))
        for j in range(len(t)):
            prev_c = c[lo[j]:j]
            res[j] = np.sum(prev_c >= t[j])
        out.loc[ids] = res
    return out


def seller_handling(df, prior_days=3.0, strength=5):
    """Среднее время «одобрение → перевозчик» у продавца по заказам, переданным перевозчику до момента решения."""
    ev = df.dropna(subset=["order_delivered_carrier_date"])[["seller_id", "order_delivered_carrier_date", "t"]].copy()
    ev["days"] = ((ev.order_delivered_carrier_date - ev.t).dt.total_seconds() / 86400).clip(0, 60)
    ev = ev.sort_values("order_delivered_carrier_date")
    ev["n"] = ev.groupby("seller_id").cumcount() + 1
    ev["s"] = ev.groupby("seller_id").days.cumsum()
    ev = ev.rename(columns={"order_delivered_carrier_date": "tc"})[["seller_id", "tc", "n", "s"]]
    q = df[["order_id", "seller_id", "t"]].sort_values("t")
    out = pd.merge_asof(q, ev.rename(columns={"tc": "t"}), on="t", by="seller_id", allow_exact_matches=False)
    val = (out.s.fillna(0) + strength * prior_days) / (out.n.fillna(0) + strength)
    return pd.Series(val.to_numpy(), index=out.order_id.to_numpy())


def history_dz2(d, extra):
    """История продавца по правилам ДЗ 2: без итогового статуса прошлых заказов и без собственного исхода."""
    o = extra["orders_all"].merge(extra["first_seller"], on="order_id")
    t_end = o.order_estimated_delivery_date + pd.Timedelta(days=1)
    in_time = o.order_delivered_customer_date < t_end
    ev = pd.DataFrame({"order_id": o.order_id, "seller_id": o.seller_id, "late": (~in_time).astype(int),
                       "known_at": o.order_delivered_customer_date.where(in_time, t_end)}).sort_values("known_at")
    ev["done"] = ev.groupby("seller_id").cumcount() + 1
    ev["bad"] = ev.groupby("seller_id").late.cumsum()
    q = d[["order_id", "seller_id", "t"]].sort_values("t")
    h = pd.merge_asof(q, ev.rename(columns={"known_at": "t"})[["seller_id", "t", "done", "bad"]], on="t", by="seller_id",
                      allow_exact_matches=False).set_index("order_id")[["done", "bad"]].fillna(0).reindex(d.order_id)
    own = ev.set_index("order_id").reindex(d.order_id)
    seen = own.known_at.to_numpy() < d.t.to_numpy()
    done, bad = h.done.to_numpy() - seen, h.bad.to_numpy() - seen * own.late.to_numpy()
    return d.assign(seller_late_rate=(bad + STRENGTH * PRIOR) / (done + STRENGTH), log_seller_done=np.log1p(done))


def build(verbose=True):
    T = {n.replace("olist_", "").replace("_dataset", ""): load_table(n) for n in FILES}
    T["order_items"][["price", "freight_value"]] = T["order_items"][["price", "freight_value"]] / BRL_PER_USD
    T["order_payments"]["payment_value"] = T["order_payments"]["payment_value"] / BRL_PER_USD

    dates = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
             "order_delivered_customer_date", "order_estimated_delivery_date"]
    orders = T["orders"].copy()
    for col in dates:
        orders[col] = pd.to_datetime(orders[col])
    df = orders[orders.order_status.isin(["delivered", "shipped"])].copy()
    df = df[~(df.order_status.eq("delivered") & df.order_delivered_customer_date.isna())]
    df["t"] = df.order_approved_at.fillna(df.order_purchase_timestamp)
    end_obs = orders[dates[:4]].max().max()
    und = df[df.order_delivered_customer_date.isna()]
    df = df.drop(und.index[und.order_estimated_delivery_date >= end_obs.normalize()])
    df["late"] = ((df.order_delivered_customer_date.dt.normalize() > df.order_estimated_delivery_date)
                  | df.order_delivered_customer_date.isna()).astype(int)
    df["promise_passed"] = df.order_estimated_delivery_date + pd.Timedelta(days=1)
    df["known_at"] = pd.to_datetime(np.where(df.late.eq(1), df.promise_passed, df.order_delivered_customer_date))

    reviews_unused = None
    customers, items, products = T["customers"], T["order_items"], T["products"]
    con = df.merge(customers[["customer_id", "customer_unique_id"]], on="customer_id").merge(
        items.groupby("order_id").agg(price=("price", "sum")), on="order_id")
    end = orders.order_purchase_timestamp.max()
    first = con.sort_values("order_purchase_timestamp").groupby("customer_unique_id").head(1)
    first = first[first.order_purchase_timestamp < end - pd.Timedelta(days=180)]
    later = orders.merge(customers[["customer_id", "customer_unique_id"]], on="customer_id")[["customer_unique_id", "order_purchase_timestamp"]]
    pairs = first[["customer_unique_id", "order_purchase_timestamp"]].merge(later, on="customer_unique_id", suffixes=("", "_next"))
    gap = pairs.order_purchase_timestamp_next - pairs.order_purchase_timestamp
    returned = set(pairs.loc[(gap > pd.Timedelta(hours=1)) & (gap <= pd.Timedelta(days=180)), "customer_unique_id"])
    first["repeat"] = first.customer_unique_id.isin(returned).astype(int)
    rep = first.groupby("late").repeat.mean()
    repeat_drop = rep[0] - rep[1]
    avg_order_2026 = (con.price * con.order_purchase_timestamp.dt.year.map(to_2026)).mean()

    it = items.merge(products[["product_id", "product_category_name", "product_weight_g",
                               "product_length_cm", "product_height_cm", "product_width_cm"]], on="product_id", how="left")
    it["volume"] = it.product_length_cm * it.product_height_cm * it.product_width_cm
    per_order = it.groupby("order_id").agg(price=("price", "sum"), freight=("freight_value", "sum"),
                                           n_items=("order_item_id", "size"), n_sellers=("seller_id", "nunique"),
                                           weight=("product_weight_g", "sum"), volume=("volume", "sum"),
                                           seller_id=("seller_id", "first"), category=("product_category_name", "first"))
    df = df.merge(per_order, on="order_id")
    df = df.merge(customers[["customer_id", "customer_zip_code_prefix", "customer_state"]], on="customer_id")
    df = df.merge(T["sellers"][["seller_id", "seller_zip_code_prefix", "seller_state"]], on="seller_id")
    pay = T["order_payments"].groupby("order_id").agg(pay_type=("payment_type", "first"), installments=("payment_installments", "max"))
    df = df.merge(pay, on="order_id", how="left")

    df["promise_days"] = (df.order_estimated_delivery_date - df.order_purchase_timestamp.dt.normalize()).dt.days
    df["approve_hours"] = (df.t - df.order_purchase_timestamp).dt.total_seconds() / 3600
    df["weekday"] = df.order_purchase_timestamp.dt.dayofweek.astype(str)
    df["same_state"] = (df.customer_state == df.seller_state).astype(int)
    df["freight_2026"] = df.freight * df.order_purchase_timestamp.dt.year.map(to_2026)

    geo = T["geolocation"].groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].median()
    cust = geo.reindex(df.customer_zip_code_prefix).to_numpy()
    sell = geo.reindex(df.seller_zip_code_prefix).to_numpy()
    df["dist_km"] = haversine_km(cust[:, 0], cust[:, 1], sell[:, 0], sell[:, 1])

    events = df[["seller_id", "known_at", "late"]].sort_values("known_at").copy()
    events["seller_done"] = events.groupby("seller_id").cumcount() + 1
    events["seller_late"] = events.groupby("seller_id").late.cumsum()
    history = pd.merge_asof(df[["order_id", "seller_id", "t"]].sort_values("t"),
                            events.rename(columns={"known_at": "t"})[["seller_id", "t", "seller_done", "seller_late"]],
                            on="t", by="seller_id", direction="backward", allow_exact_matches=False)
    df = df.merge(history[["order_id", "seller_done", "seller_late"]], on="order_id")
    df[["seller_done", "seller_late"]] = df[["seller_done", "seller_late"]].fillna(0)
    df["seller_late_rate"] = (df.seller_late + STRENGTH * PRIOR) / (df.seller_done + STRENGTH)
    df["log_seller_done"] = np.log1p(df.seller_done)

    # оперативные признаки для B: доступны в момент решения, но требуют живых данных логистики
    df["platform_late_30d"] = df.order_id.map(rolling_known_rate(df))
    df["state_late_30d"] = df.order_id.map(rolling_known_rate(df, key="customer_state", strength=20))
    df["seller_backlog_14d"] = df.order_id.map(seller_backlog(df))
    df["seller_handling_days"] = df.order_id.map(seller_handling(df))
    ts = df.sort_values("t").set_index("t").order_id
    cnt = ts.rolling("7D").count().shift(1)
    cnt = cnt[~cnt.index.duplicated(keep="first")]
    df["platform_orders_7d"] = df.t.map(cnt).fillna(0).to_numpy() / 1000

    split = pd.Timestamp("2018-01-01")
    tune_start = pd.Timestamp("2017-09-01")
    train = df[(df.t >= "2017-01-01") & (df.promise_passed < split)].copy()
    test = df[(df.t >= split) & (df.t < "2018-09-01")].copy().reset_index(drop=True)
    top_categories = train.category.value_counts().index[:30]
    df["cat"] = df.category.where(df.category.isin(top_categories), "other")
    for part in (train, test):
        part["cat"] = part.category.where(part.category.isin(top_categories), "other")
    fit_tune = train[(train.t < tune_start) & (train.promise_passed < tune_start)].copy().reset_index(drop=True)
    tune = train[train.t >= tune_start].copy().reset_index(drop=True)
    train = train.reset_index(drop=True)

    sac = BASE["sac_brl_2019"] * to_2026(2019) / BRL_PER_USD
    extra = {"repeat_drop": repeat_drop, "avg_order_2026": avg_order_2026, "sac_cost": sac,
             "orders_all": orders, "top_categories": list(top_categories),
             "first_seller": items.drop_duplicates("order_id")[["order_id", "seller_id"]]}
    return df, fit_tune, tune, train, test, extra


def make_late_cost(extra):
    def late_cost(d, P=BASE):
        sac = P["sac_brl_2019"] * to_2026(2019) / BRL_PER_USD
        repeat = extra["repeat_drop"] * extra["avg_order_2026"] * P["take_rate"]
        return P["late_mult"] * (P["contacts"] * sac + P["refund"] * np.asarray(d["freight_2026"], dtype=float) + repeat)
    return late_cost
