"""Калькулятор. Все числа приходят словарём p, глобальных цен здесь нет: поменяли одно число — пересчиталось всё."""
import math

import numpy as np
import pandas as pd


def check_cost(p):
    return p["minute_cost"] * p["check_min"]


def late_cost(d, p):
    return p["late_mult"] * (p["contact"] + p["refund"] * np.asarray(d["freight_2026"], dtype=float) + p["repeat"])


def threshold(d, p):
    return check_cost(p) / (p["p_fix"] * late_cost(d, p))


def costs(d, check, p, w=None):
    check, late, L = np.asarray(check, dtype=float), d.late.to_numpy(), late_cost(d, p)
    w = np.ones(len(d)) if w is None else w
    staff, lat = check_cost(p) * check, late * L * (1 - p["p_fix"] * check)
    mean = lambda x: float(np.sum(w * x) / w.sum())
    return {"per_order": mean(staff + lat), "checks": mean(staff), "damage": mean(lat), "checked": mean(check),
            "visible_late": mean(late * (1 - p["p_fix"] * check))}


def regret(d, check, p):
    """Насколько решение дороже лучшего решения задним числом."""
    check, late, L, C = np.asarray(check, dtype=float), d.late.to_numpy(), late_cost(d, p), check_cost(p)
    best = np.where(late == 1, np.minimum(C + L * (1 - p["p_fix"]), L), 0.0)
    return check * C + late * L * (1 - p["p_fix"] * check) - best


def tune_m(d, score, p):
    """Самый большой множитель порога m ≤ 1, при котором клиенты видят не больше late_limit опозданий."""
    thr = threshold(d, p)
    for m in np.geomspace(0.02, 1, 200)[::-1]:
        if costs(d, score > thr * m, p)["visible_late"] <= p["late_limit"]:
            return float(m)
    return np.nan


def checks_per_day(p):
    return p["hours_week"] * p["productive"] * 60 / p["check_min"] / 7


def fte_hours(p):
    return p["hours_week"] * 4.33 * p["productive"]


def machines(n, q, peak_rps, p):
    by_volume = math.ceil(n / (q * 3600 * p["H"] * p["u"]))
    by_peak = math.ceil(peak_rps / (q * p["u"]))
    return max(by_volume, by_peak, int(p["min_machines"]))


def machine_month(kind, p):
    return p[f"{kind}_hour"] * p["H"] + p["disk"]


def api_down(p):
    """Доля обращений, где B так и не ответила: сервис лежит или три попытки подряд неудачны."""
    return p["api_outage"] + (1 - p["api_outage"]) * p["api_fail"] ** 3


def api_bill(calls, p):
    if calls <= 0:
        return 0.0
    failed = sum(p["api_fail"] ** k for k in (1, 2, 3)) * p["bill_failed"]
    paid = calls * (1 - api_down(p) + failed)
    return min(paid, p["api_tier"]) * p["api_price_1"] + max(paid - p["api_tier"], 0) * p["api_price_2"] + p["api_hosting"]


def expected_check(v, p):
    """Решение с учётом запасного варианта: пока B недоступна, решает fallback."""
    check = np.asarray(v["check"], dtype=float)
    if v["b"] is None:
        return check
    down = api_down(p) * np.asarray(v["esc"], dtype=float)
    return (1 - down) * check + down * np.asarray(v["fallback"], dtype=float)


def monthly(d, v, p, n=None, peak_factor=1.0):
    """Строка итоговой таблицы: деньги, качество и загрузка людей за месяц при n заказах."""
    n = n or p["N"]
    scale = n / p["N"]
    peak = p["peak_rps"] * scale * peak_factor
    check = expected_check(v, p)
    c, esc = costs(d, check, p), float(np.mean(v["esc"]))
    r = {"заказов": n, "вызовов B": n * esc, "проверок": n * c["checked"], "видят опозданий": c["visible_late"],
         "ошибок на 1000": 1000 * float(np.mean(regret(d, np.round(check), p) > 1e-9))}
    r["машин A"] = machines(n, p[f"q_a_{v['device']}"], peak, p) if v["device"] else 0
    r["машин B"] = machines(n * esc, p["q_b_cpu"], peak * esc, p) if v["b"] == "self" else 0
    r["машины, $"] = r["машин A"] * (machine_month(v["device"], p) if v["device"] else 0) + r["машин B"] * machine_month("cpu", p)
    r["API, $"] = api_bill(n * esc, p) if v["b"] == "api" else 0.0
    r["проверки, $"] = n * c["checks"]
    r["поддержка, $"] = p["ds_support"] if v["model"] else 0.0
    r["ущерб, $"] = n * c["damage"]
    r["всего, $"] = r["машины, $"] + r["API, $"] + r["проверки, $"] + r["поддержка, $"] + r["ущерб, $"]
    r["выручка, $"] = n * p["commission"]
    r["результат, $"] = r["выручка, $"] - r["всего, $"]
    by_day = pd.Series(check, index=d.t.dt.normalize()).groupby(level=0).sum().asfreq("D", fill_value=0)
    by_day = by_day * (n / (len(d) / d.t.dt.to_period("M").nunique()))
    cap, queue, worst = p["staff"] * checks_per_day(p), 0.0, 0.0
    for x in by_day * peak_factor:
        queue = max(0.0, queue + x - cap)
        worst = max(worst, queue)
    r["людей в пиковый день"] = math.ceil(by_day.max() * peak_factor / checks_per_day(p) - 1e-9)
    r["очередь, дней"] = worst / cap
    broken = []
    if c["visible_late"] > p["late_limit"] + 1e-12:
        broken.append("8% опозданий")
    if r["людей в пиковый день"] > p["staff"]:
        broken.append("смены")
    r["ограничения"] = "ок" if not broken else "НАРУШЕНО: " + ", ".join(broken)
    return r


def month_table(d, variants, p, n=None, peak_factor=1.0, base="текущий процесс"):
    t = pd.DataFrame({k: monthly(d, v, p, n, peak_factor) for k, v in variants.items()}).T
    num = [c for c in t.columns if c != "ограничения"]
    t[num] = t[num].astype(float)
    t["эффект, $"] = t.loc[base, "всего, $"] - t["всего, $"]
    t["$ на заказ"] = t["всего, $"] / t["заказов"]
    t["$ на заказ вовремя"] = t["всего, $"] / (t["заказов"] * (1 - t["видят опозданий"]))
    return t
