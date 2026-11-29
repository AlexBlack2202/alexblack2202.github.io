# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-chon-dac-trung-ben-trong-cross-validation.md
import numpy as np
from sklearn.feature_selection import f_classif

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 4.0, 6.0])
dx, dy = x - x.mean(), y - y.mean()
r = float((dx * dy).sum() / np.sqrt((dx**2).sum() * (dy**2).sum()))
print("tu so", float((dx * dy).sum()), "mau so",
      float(np.sqrt((dx**2).sum() * (dy**2).sum())), "r", r)

xc = np.array([1.0, 2.0, 1.0, 5.0, 6.0, 7.0])
yc = np.array([0, 0, 0, 1, 1, 1])
g0, g1 = xc[yc == 0], xc[yc == 1]
lon = xc.mean()
ssb = len(g0) * (g0.mean() - lon) ** 2 + len(g1) * (g1.mean() - lon) ** 2
ssw = ((g0 - g0.mean()) ** 2).sum() + ((g1 - g1.mean()) ** 2).sum()
f_tay = (ssb / 1) / (ssw / (len(xc) - 2))
f_lib, p_lib = f_classif(xc.reshape(-1, 1), yc)
print("nhom 0 trung binh", round(float(g0.mean()), 4), "nhom 1", round(float(g1.mean()), 4),
      "lon", round(float(lon), 4))
print("ssb", round(float(ssb), 4), "ssw", round(float(ssw), 4))
print("F tay", round(float(f_tay), 4), "F thu vien", round(float(f_lib[0]), 4),
      "p", round(float(p_lib[0]), 6), "khop", bool(np.isclose(f_tay, f_lib[0])))

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def bang_khach(n=300, seed=9):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(3.0, n).astype(float)
    recency = rng.integers(1, 31, n).astype(float)
    spend = np.round(rng.gamma(2.0, 400.0, n), 1)
    z = 1.2 - 0.10 * recency + 0.0009 * spend + 0.20 * orders
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    noise = rng.normal(size=(n, 2))
    return np.column_stack([orders, recency, spend, noise]), y

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("select", SelectKBest(f_classif, k=3)),
    ("model", LogisticRegression(max_iter=1000)),
])
X, y = bang_khach()
diem = cross_val_score(pipe, X, y, cv=3, scoring="roc_auc")
print("CV AUC", np.round(diem, 4).tolist(), "trung binh", round(float(diem.mean()), 4))
pipe.fit(X, y)
sel = pipe.named_steps["select"]
print("diem F", np.round(sel.scores_, 3).tolist())
print("cot duoc chon", np.flatnonzero(sel.get_support()).tolist())
print("so cot sau chon", int(sel.get_support().sum()))

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def duong_chon(k):
    return Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=k)),
        ("model", LogisticRegression(max_iter=1000)),
    ])

rng = np.random.default_rng(7)
n, p, k = 160, 100, 5
X = rng.normal(size=(n, p))
y = (rng.random(n) < 0.5).astype(int)
scale = StandardScaler().fit(X)
chon = SelectKBest(f_classif, k=k).fit(scale.transform(X), y)
ngoai = cross_val_score(
    LogisticRegression(max_iter=1000),
    scale.transform(X)[:, chon.get_support()], y, cv=3, scoring="roc_auc")
trong = cross_val_score(duong_chon(k), X, y, cv=3, scoring="roc_auc")
print("bang", n, "hang x", p, "cot, k", k, "- nhãn ngẫu nhiên, không tín hiệu")
print("chon ngoai CV", np.round(ngoai, 4).tolist(), "trung binh", round(float(ngoai.mean()), 4))
print("chon trong CV", np.round(trong, 4).tolist(), "trung binh", round(float(trong.mean()), 4))
print("chenh lech", round(float(ngoai.mean() - trong.mean()), 4))

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def nhieu_rong(n=300, seed=14, so_nhieu=20):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(3.0, n).astype(float)
    recency = rng.integers(1, 31, n).astype(float)
    spend = np.round(rng.gamma(2.0, 400.0, n), 1)
    z = 1.2 - 0.10 * recency + 0.0009 * spend + 0.20 * orders
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([orders, recency, spend, rng.normal(size=(n, so_nhieu))]), y

def duong_chon(k):
    return Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=k)),
        ("model", LogisticRegression(max_iter=1000)),
    ])

X, y = nhieu_rong()
k = 3
scale = StandardScaler().fit(X)
chon = SelectKBest(f_classif, k=k).fit(scale.transform(X), y)
ngoai = cross_val_score(
    LogisticRegression(max_iter=1000),
    scale.transform(X)[:, chon.get_support()], y, cv=3, scoring="roc_auc")
trong = cross_val_score(duong_chon(k), X, y, cv=3, scoring="roc_auc")
print("so cot vao", X.shape[1], "k", k)
print("chon ngoai CV", np.round(ngoai, 4).tolist(), "trung binh", round(float(ngoai.mean()), 4))
print("chon trong CV", np.round(trong, 4).tolist(), "trung binh", round(float(trong.mean()), 4))
print("chenh lech", round(float(ngoai.mean() - trong.mean()), 4))
print("cot ngoai CV chon", np.flatnonzero(chon.get_support()).tolist())

import timeit

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif

rng = np.random.default_rng(3)
for n, p in [(500, 20), (500, 200), (5000, 20)]:
    X = rng.normal(size=(n, p))
    y = (rng.random(n) < 0.4).astype(int)
    reps = 20
    t = min(timeit.repeat(lambda: SelectKBest(f_classif, k=5).fit_transform(X, y),
                          number=reps, repeat=3)) / reps
    print(f"{n} x {p}: {t * 1e3:7.3f} ms/lan")

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler

def bang_khach(n=300, seed=9):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(3.0, n).astype(float)
    recency = rng.integers(1, 31, n).astype(float)
    spend = np.round(rng.gamma(2.0, 400.0, n), 1)
    z = 1.2 - 0.10 * recency + 0.0009 * spend + 0.20 * orders
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    noise = rng.normal(size=(n, 2))
    return np.column_stack([orders, recency, spend, noise]), y

dem = np.zeros(3, dtype=int)
for seed in (9, 19, 29, 39, 49):
    X, y = bang_khach(seed=seed)
    sel = SelectKBest(f_classif, k=3).fit(StandardScaler().fit_transform(X), y)
    dem += sel.get_support()[:3]
print("so lan duoc chon tren 5 seed (cot 0..2)", dem.tolist())
X, y = bang_khach(seed=9)
sel = SelectKBest(f_classif, k=3).fit(StandardScaler().fit_transform(X), y)
print("hai cot nhieu co duoc chon khong", sel.get_support()[3:].tolist())
