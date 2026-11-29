"""Dữ liệu mô phỏng, không chứa khách hàng thật; Python >=3.11, sklearn 1.9.1.

Một hàng = một khách, quan sát ngày 1–30, nhãn từ ngày 31–60.
Không dùng các nhãn tương lai để tạo đặc trưng. Mọi số tiền: nghìn đồng.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

NUMERIC = ["orders", "recency", "spend"]
CATEGORICAL = ["channel"]

def customers(n=600, seed=42):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(3, n) + 1
    recency = rng.integers(1, 31, n)
    spend = np.round(orders * rng.uniform(35, 85, n), 2)
    channel = rng.choice(["store", "web", "phone"], n, p=[.5, .35, .15])
    frame = pd.DataFrame(dict(orders=orders, recency=recency, spend=spend,
                              channel=channel))
    logit = -.7 + .28 * orders - .075 * recency + .25 * (channel == "web")
    returned = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    next_spend = np.maximum(0, 25 + .55 * spend - 2 * recency
                           + 18 * (channel == "web") + rng.normal(0, 25, n))
    return frame, returned, np.round(next_spend, 2)

def classification(seed=42):
    X, y, _ = customers(seed=seed)
    return train_test_split(X[NUMERIC], y, test_size=.25,
                            random_state=42, stratify=y)

def regression(seed=42):
    X, _, y = customers(seed=seed)
    return train_test_split(X[NUMERIC], y, test_size=.25, random_state=42)

def mixed(seed=42):
    X, y, _ = customers(seed=seed)
    return train_test_split(X, y, test_size=.25, random_state=42, stratify=y)

def daily_sales(n=240, seed=42):
    rng = np.random.default_rng(seed)
    day = np.arange(n)
    temperature = 28 + 4 * np.sin(day / 20) + rng.normal(0, 1, n)
    promo = (day % 11 == 0).astype(int)
    weekend = (day % 7 >= 5).astype(int)
    demand = 30 + .04 * day + 1.5 * (temperature - 28) + 10 * promo + 7 * weekend
    sales = np.maximum(0, demand + rng.normal(0, 3, n))
    return pd.DataFrame(dict(day=day, temperature=temperature, promo=promo,
                             weekend=weekend, sales=sales))

def feedback():
    # Bộ nhỏ chỉ để minh họa API, không dùng để tuyên bố chất lượng NLP.
    positive = ["giao nhanh", "hàng tốt", "nhân viên vui vẻ", "đóng gói đẹp",
                "giá tốt", "giao đúng giờ", "sản phẩm đẹp", "rất hài lòng",
                "đóng gói tốt", "phục vụ nhanh", "mua rất vui", "chất lượng tốt"]
    negative = ["giao chậm", "hàng hỏng", "nhân viên khó chịu", "đóng gói rách",
                "giá đắt", "giao trễ giờ", "sản phẩm lỗi", "rất thất vọng",
                "đóng gói xấu", "phục vụ chậm", "mua rất bực", "chất lượng kém"]
    return positive + negative, np.array([1] * len(positive) + [0] * len(negative))
