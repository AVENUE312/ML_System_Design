"""Паспорта признаков и проверочного набора. Смысл задан здесь, числа считаются по данным."""
import hashlib

import pandas as pd

from olist_hw2 import CAT, FEATS

ORDERS, CATALOG, PAY, REF = "команда заказов", "команда каталога", "команда платежей", "команда логистики"
FEATURES = {
    "promise_days": ("Сколько дней мы обещали на доставку?", "сам заказ", "orders, известно при покупке", ORDERS),
    "approve_hours": ("Сколько часов прошло от покупки до одобрения оплаты?", "сам заказ", "orders, известно в момент решения", ORDERS),
    "price": ("Сколько стоят товары заказа, $?", "сам заказ", "order_items, известно при покупке", ORDERS),
    "freight": ("Сколько стоит доставка, $?", "сам заказ", "order_items, известно при покупке", ORDERS),
    "weight": ("Сколько весит заказ, г?", "карточка на момент покупки", "products, даты изменения нет", CATALOG),
    "volume": ("Какой объём у заказа, см³?", "карточка на момент покупки", "products, даты изменения нет", CATALOG),
    "dist_km": ("Сколько км от продавца до покупателя?", "справочник", "geolocation, даты изменения нет", REF),
    "n_items": ("Сколько товаров в заказе?", "сам заказ", "order_items, известно при покупке", ORDERS),
    "n_sellers": ("Сколько продавцов в заказе?", "сам заказ", "order_items, известно при покупке", ORDERS),
    "installments": ("На сколько платежей разбита оплата?", "сам заказ", "order_payments, известно при оплате", PAY),
    "pay_type": ("Чем платили?", "сам заказ", "order_payments, известно при оплате", PAY),
    "seller_late_rate": ("Какая доля прошлых заказов продавца не пришла в срок?", "вся история, исход известен строго до t", "orders; исход отстаёт на срок доставки", ORDERS),
    "log_seller_done": ("Сколько исходов продавца уже известно?", "вся история, исход известен строго до t", "orders; исход отстаёт на срок доставки", ORDERS),
    "same_state": ("Продавец и покупатель в одном штате?", "сам заказ", "customers, sellers, известно при покупке", ORDERS),
    "customer_state": ("В какой штат везём?", "сам заказ", "customers, известно при покупке", ORDERS),
    "seller_state": ("Из какого штата везём?", "сам заказ", "sellers, известно при покупке", ORDERS),
    "cat": ("Какая категория у первого товара?", "карточка на момент покупки", "products, даты изменения нет", CATALOG),
    "weekday": ("В какой день недели купили?", "сам заказ", "orders, известно при покупке", ORDERS),
}


def _show(x):
    return f"{x:.3g}" if abs(x) < 1000 else f"{x:,.0f}".replace(",", " ")


def md_table(t):
    head = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns)
    return "\n".join([head] + ["| " + " | ".join(map(str, r)) + " |" for r in t.to_numpy()])


def feature_passport(df, auc):
    rows = []
    for f in FEATS:
        question, window, source, owner = FEATURES[f]
        col = df["category" if f == "cat" else f]
        if f in CAT:
            top = {"0": "понедельник"}.get(col.mode()[0], col.mode()[0])
            spread = f"{col.nunique()} знач., чаще {top}"
        else:
            spread = " / ".join(_show(col.quantile(q)) for q in (0.05, 0.5, 0.95)).replace(".", ",")
        gap = {"cat": "→ other", "pay_type": "→ unknown"}.get(f, "→ 0")
        fresh = "раз в сутки" if f in ("seller_late_rate", "log_seller_done") else ("при изменении" if "даты изменения нет" in source else "в самом запросе")
        rows.append({"Признак": f"`{f}`", "Вопрос к прошлому": question, "Окно": window, "Источник и задержка": source, "Свежесть в работе": fresh,
                     "5% / 50% / 95%": spread, "Пропуски": f"{col.isna().sum()} {gap}" if col.isna().any() else "нет",
                     "ROC-AUC в одиночку": f"{auc[f]:.3f}".replace(".", ","), "Владелец источника": owner})
    return pd.DataFrame(rows)


def months_table(d):
    m = d.groupby("month").agg(n=("late", "size"), late=("late", "mean"), sellers=("seller_id", "nunique"),
                               lost=("order_delivered_customer_date", lambda s: s.isna().sum()), promise=("promise_days", "median"))
    return pd.DataFrame({"Месяц": m.index.astype(str), "Заказов": m.n.to_numpy(), "Опоздали": [f"{x:.1%}".replace(".", ",") for x in m.late],
                         "Продавцов": m.sellers.to_numpy(), "Не доставлено": m.lost.to_numpy(), "Обещанный срок, медиана, дней": m.promise.astype(int).to_numpy()})


def ids_hash(d):
    return hashlib.sha256("\n".join(d.order_id).encode()).hexdigest()[:16]
