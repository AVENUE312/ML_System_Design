"""ДЗ 2: выборка Olist, метка «опоздал», момент её известности, признаки на момент решения, снимок данных на дату."""
import hashlib
import os
import urllib.request

import numpy as np
import pandas as pd

SEED = 2026
BRL_PER_USD = 5.54
IPCA = {2017: 0.0295, 2018: 0.0375, 2019: 0.0431, 2020: 0.0452, 2021: 0.1006,
        2022: 0.0579, 2023: 0.0462, 2024: 0.0483, 2025: 0.0426}
IPCA_2026 = 0.0410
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

DATES = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
         "order_delivered_customer_date", "order_estimated_delivery_date"]
MAIN = ("delivered", "shipped")
OPEN = ("approved", "invoiced", "processing")


def to_2026(year):
    factor = 1 + IPCA_2026
    for y in range(year + 1, 2026):
        factor *= 1 + IPCA[y]
    return factor


def load_table(name):
    path = os.path.join(DATA_DIR, name + ".csv")
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        urllib.request.urlretrieve(BASE_URL + name + ".csv", path)
    rows, sha = FILES[name]
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != sha:
            raise ValueError(f"{name}: контрольная сумма не совпала")
    table = pd.read_csv(path)
    if len(table) != rows:
        raise ValueError(f"{name}: {len(table)} строк вместо {rows}")
    return table


def load_raw():
    raw = {n.replace("olist_", "").replace("_dataset", ""): load_table(n) for n in FILES}
    for col in DATES:
        raw["orders"][col] = pd.to_datetime(raw["orders"][col])
    return raw


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat2 - lat1) / 2) ** 2
                                        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2))


def add_label(orders):
    """late, promise_passed и known_at. Недоставленный заказ опоздал, когда закончился обещанный день."""
    d = orders.copy()
    d["t"] = d.order_approved_at.fillna(d.order_purchase_timestamp)
    d["promise_passed"] = d.order_estimated_delivery_date + pd.Timedelta(days=1)
    in_time = d.order_delivered_customer_date < d.promise_passed
    d["late"] = (~in_time).astype(int)
    d["known_at"] = d.order_delivered_customer_date.where(in_time, d.promise_passed)
    return d


def snapshot(orders, day, approved_only=True):
    """Что было известно к началу дня `day`: будущие отметки времени стёрты, статус не используется."""
    s = orders[orders.order_purchase_timestamp < day].copy()
    s["t"] = s.order_approved_at.fillna(s.order_purchase_timestamp)
    if approved_only:
        s = s[s.t < day]
    for col in ("order_delivered_carrier_date", "order_delivered_customer_date"):
        s[col] = s[col].where(s[col] < day)
    promise_passed = s.order_estimated_delivery_date + pd.Timedelta(days=1)
    delivered = s.order_delivered_customer_date.notna()
    s["label"] = np.select([delivered & (s.order_delivered_customer_date < promise_passed), promise_passed <= day],
                           [0.0, 1.0], default=np.nan)
    s["mature"] = promise_passed <= day
    return s


def seller_events(raw):
    """Исходы всех заказов с товарами. Итоговый статус не используется: в момент решения его ещё нет."""
    first = raw["order_items"].drop_duplicates("order_id")[["order_id", "seller_id"]]
    return add_label(raw["orders"]).merge(first, on="order_id")[["order_id", "seller_id", "known_at", "late"]]


def _known_before(ev, q, moment):
    """Сколько исходов продавца известно строго до момента и сколько из них опоздания."""
    right = ev.rename(columns={"known_at": "asof"})[["seller_id", "asof", "done", "bad"]]
    left = q.assign(asof=moment).sort_values("asof")
    h = pd.merge_asof(left, right, on="asof", by="seller_id", allow_exact_matches=False)
    return h.set_index("order_id")[["done", "bad"]].fillna(0).reindex(q.order_id).to_numpy()


def seller_history(events, decisions, nightly=False, lag_days=0, window_days=None):
    """Исходы продавца, известные строго до момента решения. Собственный исход заказа исключён.

    nightly: история пересчитана ночью, до полуночи дня решения. lag_days: задержка доставки событий.
    window_days: только исходы за последние столько дней; None — вся история."""
    asof = (decisions.t.dt.normalize() if nightly else decisions.t) - pd.Timedelta(days=lag_days)
    ev = events.sort_values("known_at").copy()
    ev["done"] = ev.groupby("seller_id").cumcount() + 1
    ev["bad"] = ev.groupby("seller_id").late.cumsum()
    q = decisions[["order_id", "seller_id"]]
    h = _known_before(ev, q, asof)
    own = events.set_index("order_id").reindex(decisions.order_id)
    known, bad = own.known_at.to_numpy(), own.late.fillna(0).to_numpy()
    seen = known < asof.to_numpy()
    if window_days is not None:
        left_edge = asof - pd.Timedelta(days=window_days)
        h = h - _known_before(ev, q, left_edge)
        seen &= ~(known < left_edge.to_numpy())
    return pd.DataFrame({"done": h[:, 0] - seen, "bad": h[:, 1] - seen * bad})


def add_history(df, events, **kw):
    h = seller_history(events, df, **kw)
    df = df.copy()
    df["seller_done"], df["seller_late"] = h.done.to_numpy(), h.bad.to_numpy()
    df["seller_late_rate"] = (df.seller_late + STRENGTH * PRIOR) / (df.seller_done + STRENGTH)
    df["log_seller_done"] = np.log1p(df.seller_done)
    return df


def build(raw, statuses=MAIN, canceled_late=True, **history):
    o = raw["orders"]
    df = o[o.order_status.isin(statuses)]
    df = df[~(df.order_status.eq("delivered") & df.order_delivered_customer_date.isna())]
    if "canceled" in statuses:
        df = df[df.order_status.ne("canceled") | df.order_approved_at.notna()]
    df = add_label(df)
    end = o[DATES[:4]].max().max()
    df = df[df.order_delivered_customer_date.notna() | (df.promise_passed <= end)]
    if not canceled_late:
        df.loc[df.order_status.eq("canceled"), "late"] = 0

    it = raw["order_items"].merge(raw["products"], on="product_id", how="left")
    it["volume"] = it.product_length_cm * it.product_height_cm * it.product_width_cm
    per_order = it.groupby("order_id").agg(
        price=("price", "sum"), freight=("freight_value", "sum"), n_items=("order_item_id", "size"),
        n_sellers=("seller_id", "nunique"), weight=("product_weight_g", "sum"), volume=("volume", "sum"),
        seller_id=("seller_id", "first"), category=("product_category_name", "first"))
    per_order[["price", "freight"]] /= BRL_PER_USD
    pay = raw["order_payments"].groupby("order_id").agg(pay_type=("payment_type", "first"),
                                                        installments=("payment_installments", "max"))
    df = (df.merge(per_order, on="order_id")
          .merge(raw["customers"][["customer_id", "customer_zip_code_prefix", "customer_state"]], on="customer_id")
          .merge(raw["sellers"][["seller_id", "seller_zip_code_prefix", "seller_state"]], on="seller_id")
          .merge(pay, on="order_id", how="left"))

    df["promise_days"] = (df.order_estimated_delivery_date - df.order_purchase_timestamp.dt.normalize()).dt.days
    df["approve_hours"] = (df.t - df.order_purchase_timestamp).dt.total_seconds() / 3600
    df["weekday"] = df.order_purchase_timestamp.dt.dayofweek.astype(str)
    df["same_state"] = (df.customer_state == df.seller_state).astype(int)
    df["freight_2026"] = df.freight * df.order_purchase_timestamp.dt.year.map(to_2026)
    geo = raw["geolocation"].groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].median()
    a, b = geo.reindex(df.customer_zip_code_prefix).to_numpy(), geo.reindex(df.seller_zip_code_prefix).to_numpy()
    df["dist_km"] = haversine_km(a[:, 0], a[:, 1], b[:, 0], b[:, 1])

    df = add_history(df, seller_events(raw), **history)
    df["month"] = df.t.dt.to_period("M")
    return df.sort_values(["t", "order_id"]).reset_index(drop=True)
