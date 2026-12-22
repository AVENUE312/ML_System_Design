"""Сверка меток и признаков: всё пересчитано из сырых CSV без pandas и без кода olist_hw2.py."""
import csv
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from statistics import median

DATA_DIR = os.environ.get("OLIST_DATA", "data")
RATE = 5.54


def rows(name):
    with open(os.path.join(DATA_DIR, f"olist_{name}_dataset.csv"), encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def when(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S") if s else None


def num(s):
    return float(s) if s else 0.0


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    return 6371 * math.acos(min(1, math.sin(la1) * math.sin(la2) + math.cos(la1) * math.cos(la2) * math.cos(lo1 - lo2)))


def recompute(order_ids):
    orders = {r["order_id"]: r for r in rows("orders")}
    items, pays = defaultdict(list), defaultdict(list)
    for r in rows("order_items"):
        items[r["order_id"]].append(r)
    for r in rows("order_payments"):
        pays[r["order_id"]].append(r)
    products = {r["product_id"]: r for r in rows("products")}
    customers = {r["customer_id"]: r for r in rows("customers")}
    sellers = {r["seller_id"]: r for r in rows("sellers")}

    def moment(o):
        return when(o["order_approved_at"] or o["order_purchase_timestamp"])

    def outcome(o):
        """(опоздал, когда это стало известно): сравниваем календарные даты."""
        promised, got = o["order_estimated_delivery_date"][:10], o["order_delivered_customer_date"]
        if got and got[:10] <= promised:
            return 0, when(got)
        return 1, datetime.strptime(promised, "%Y-%m-%d") + timedelta(days=1)

    by_seller = defaultdict(list)
    for oid, its in items.items():
        by_seller[its[0]["seller_id"]].append(oid)

    zips = set()
    for oid in order_ids:
        zips |= {int(customers[orders[oid]["customer_id"]]["customer_zip_code_prefix"]),
                 int(sellers[items[oid][0]["seller_id"]]["seller_zip_code_prefix"])}
    points = defaultdict(list)
    for r in rows("geolocation"):
        prefix = int(r["geolocation_zip_code_prefix"])
        if prefix in zips:
            points[prefix].append((float(r["geolocation_lat"]), float(r["geolocation_lng"])))
    place = {z: (median(p[0] for p in v), median(p[1] for p in v)) for z, v in points.items()}

    out = []
    for oid in order_ids:
        o, its = orders[oid], items[oid]
        c, s = customers[o["customer_id"]], sellers[its[0]["seller_id"]]
        t, bought = moment(o), when(o["order_purchase_timestamp"])
        late, known = outcome(o)
        past = [outcome(orders[x]) for x in by_seller[its[0]["seller_id"]] if x != oid]
        past = [l for l, k in past if k < t]
        goods = [products[i["product_id"]] for i in its]
        a, b = place.get(int(c["customer_zip_code_prefix"])), place.get(int(s["seller_zip_code_prefix"]))
        out.append({
            "order_id": oid, "late": late, "known_at": known, "t": t,
            "promise_days": (when(o["order_estimated_delivery_date"]).date() - bought.date()).days,
            "approve_hours": (t - bought).total_seconds() / 3600,
            "price": sum(num(i["price"]) for i in its) / RATE, "freight": sum(num(i["freight_value"]) for i in its) / RATE,
            "weight": sum(num(g["product_weight_g"]) for g in goods),
            "volume": sum(num(g["product_length_cm"]) * num(g["product_height_cm"]) * num(g["product_width_cm"]) for g in goods),
            "dist_km": km(a, b) if a and b else math.nan,
            "n_items": len(its), "n_sellers": len({i["seller_id"] for i in its}),
            "installments": max((num(p["payment_installments"]) for p in pays[oid]), default=math.nan),
            "pay_type": pays[oid][0]["payment_type"] if pays[oid] else None,
            "seller_done": len(past), "seller_late": sum(past), "weekday": str(bought.weekday()),
            "customer_state": c["customer_state"], "seller_state": s["seller_state"],
            "same_state": int(c["customer_state"] == s["seller_state"]),
            "category": goods[0]["product_category_name"] or None})
    return out
