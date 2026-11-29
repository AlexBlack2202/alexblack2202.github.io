# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-knn-va-khoang-cach-giua-khach-hang.md
import math

def khoang_cach(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

khach = [(1.0, 0.0), (0.0, 2.0), (3.0, 0.0)]
nhan = [1, 0, 1]
moi = (0.0, 0.0)
d = [khoang_cach(moi, k) for k in khach]
print("khoang cach:", [round(v, 4) for v in d])

ba = sorted(range(3), key=lambda i: d[i])[:3]
print("ba hang xom gan nhat:", ba, "| nhan", [nhan[i] for i in ba])
print("phieu lop 1:", sum(nhan[i] for i in ba), "/", len(ba),
      "-> p =", round(sum(nhan[i] for i in ba) / len(ba), 4))

w = [1.0 / d[i] for i in ba]
p = sum(wi * nhan[i] for wi, i in zip(w, ba)) / sum(w)
print("trong so 1/d:", [round(v, 4) for v in w], "| tong", round(sum(w), 4))
print("p co trong so:", round(p, 4))

import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=1500, seed=5):
    """Ba dac trung co tin hieu, hai lop lech nhau (khoang 30% lop 1)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    z = 1.1 * X[:, 0] - 0.9 * X[:, 1] + 0.4 * X[:, 2] - 0.9
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
print("so hang", len(y), "| ty le lop 1 %.3f" % float(y.mean()))
mo = KNeighborsClassifier(n_neighbors=3).fit([[1, 0], [0, 2], [3, 0]], [1, 0, 1])
print("vi du ba hang: p(lop 1) = %.4f" % float(mo.predict_proba([[0, 0]])[0, 1]))
mo_d = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(
    [[1, 0], [0, 2], [3, 0]], [1, 0, 1])
print("cung vi du, weights=distance: %.4f" % float(mo_d.predict_proba([[0, 0]])[0, 1]))

print("%-6s %-32s %8s" % ("k", "diem 5 fold", "trung binh"))
for k in (1, 3, 15, 45, 99):
    pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    s = cross_val_score(pipe, X, y, cv=5, scoring="balanced_accuracy")
    print("%-6d %-32s %8.4f" % (k, np.round(s, 3).tolist(), s.mean()))
for k in (15, 45):
    pipe = make_pipeline(StandardScaler(),
                         KNeighborsClassifier(n_neighbors=k, weights="distance"))
    s = cross_val_score(pipe, X, y, cv=5, scoring="balanced_accuracy")
    print("k=%d distance%-20s %8.4f" % (k, "", s.mean()))

import timeit
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

rng = np.random.default_rng(2)
n, p = 20_000, 6
X = rng.normal(size=(n, p))
y = (rng.random(n) < 0.4).astype(int)
Xq = rng.normal(size=(2_000, p))
print("hoc %d hang, %d chieu; du doan %d hang" % (n, p, len(Xq)))

print("%-12s %10s %10s" % ("thuat toan", "fit (ms)", "predict (ms)"))
for algo in ("brute", "kd_tree", "ball_tree"):
    mo = KNeighborsClassifier(n_neighbors=15, algorithm=algo)
    t_fit = min(timeit.repeat(
        lambda: KNeighborsClassifier(n_neighbors=15, algorithm=algo).fit(X, y),
        number=1, repeat=2))
    mo.fit(X, y)
    t_pre = min(timeit.repeat(lambda: mo.predict(Xq), number=1, repeat=2))
    print("%-12s %10.1f %10.1f" % (algo, t_fit * 1e3, t_pre * 1e3))

import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=1200, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    z = 1.1 * X[:, 0] - 0.9 * X[:, 1] + 0.4 * X[:, 2] - 0.9
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
rng = np.random.default_rng(9)
print("%-14s %8s %9s %10s" % ("so cot nhieu", "so chieu", "bal.acc", "ti so d"))
for so_nhieu in (0, 5, 20, 50):
    Xq = np.column_stack([X, rng.normal(size=(len(X), so_nhieu))]) if so_nhieu else X
    pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
    s = cross_val_score(pipe, Xq, y, cv=5, scoring="balanced_accuracy")

    Z = StandardScaler().fit_transform(Xq)[:200]
    nn = NearestNeighbors(n_neighbors=len(Z)).fit(Z)
    d, _ = nn.kneighbors(Z)
    print("%-14d %8d %9.4f %10.3f"
          % (so_nhieu, Xq.shape[1], s.mean(), float((d[:, -1] / d[:, 1]).mean())))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=2000, seed=13):
    """Chi tieu co thang do lon nhung vo dung; tin hieu nam o so don va so ngay."""
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 260.0, n) + so_don * 120.0     # chi de lam nhieu
    z = 1.2 * (so_don - 6.0) / 3.0 + 1.0 * (ngay - 45.0) / 26.0 + rng.normal(0.0, 0.9, n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([chi_tieu, so_don, ngay]), y

X, y = du_lieu()
print("so hang", len(y), "| ty le lop 1 %.3f" % float(y.mean()))
print("trung binh tung cot:", np.round(X.mean(axis=0), 1).tolist())
print("%-34s %9s" % ("cau hinh", "bal.acc"))
for ten, pipe in [
    ("KNN k=15, khong chuan hoa", make_pipeline(KNeighborsClassifier(n_neighbors=15))),
    ("KNN k=15, co chuan hoa", make_pipeline(StandardScaler(),
                                             KNeighborsClassifier(n_neighbors=15))),
    ("Logistic, khong chuan hoa", make_pipeline(LogisticRegression(max_iter=1000))),
    ("Logistic, co chuan hoa",
     make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
]:
    s = cross_val_score(pipe, X, y, cv=5, scoring="balanced_accuracy")
    print("%-34s %9.4f" % (ten, s.mean()))
