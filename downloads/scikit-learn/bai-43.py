# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-hieu-nang-n-jobs-va-song-song-long-nhau.md
import numpy as np

# so do tu lan chay RandomForest 80 cay, 15.000 dong, min cua 3 lan
jobs = np.array([1, 2, 3, 4, 6, 8])
giay = np.array([2.364, 1.226, 0.915, 0.724, 0.589, 0.583])
tang_toc = giay[0] / giay
hieu_qua = tang_toc / jobs
for j, g, s, e in zip(jobs, giay, tang_toc, hieu_qua):
    print("n_jobs=%d: %6.3f s | tang toc %.2fx | hieu qua %.0f%%" % (j, g, s, 100 * e))

print("\nso viec khi long nhau:")
for ngoai, trong in ((1, 1), (4, 1), (1, 4), (2, 2), (4, 4), (8, 1), (1, 8)):
    print("  ngoai=%d trong=%d -> %2d viec tren 8 nhan (%s)"
          % (ngoai, trong, ngoai * trong,
             "vuot so nhan" if ngoai * trong > 8 else "trong han muc"))

def amdahl(p, a):
    return 1 / ((1 - a) + a / p)

print("\nAmdahl tren 8 nhan:")
for a in (0.99, 0.95, 0.90, 0.80):
    s = amdahl(8, a)
    print("  a=%.2f -> tang toc toi da %.2fx | hieu qua %.0f%%" % (a, s, 100 * s / 8))

# ti le do tre khi doan tung hang, n_jobs=4 so voi 1
print("\ndo tre predict_proba: n_jobs=4 %.3f ms vs n_jobs=1 %.3f ms -> cham hon %.2f lan"
      % (11.994, 2.392, 11.994 / 2.392))
assert np.isclose(2.364 / 0.583, 4.0549, atol=1e-3)

import time
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

def du_lieu(n=20000, p=12, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    z = 1.1 * X[:, 0] - 0.8 * X[:, 1] + 0.6 * X[:, 2] * X[:, 3] + 0.4 * np.sin(2 * X[:, 4])
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
Xtr, ytr, Xte, yte = X[:15000], y[:15000], X[15000:], y[15000:]
print("n=%d, 12 dac trung, 80 cay, min_samples_leaf=8" % len(y))

def do(jobs, repeat=3):
    ts, p = [], None
    for _ in range(repeat):
        m = RandomForestClassifier(n_estimators=80, min_samples_leaf=8, n_jobs=jobs,
                                   random_state=42)
        with threadpool_limits(limits=1):
            t0 = time.perf_counter(); m.fit(Xtr, ytr); t1 = time.perf_counter()
            p = m.predict_proba(Xte)[:, 1]
        ts.append(t1 - t0)
    return min(ts), p

ket = {}
for jobs in (1, 2, 3, 4, 6, 8):
    t, p = do(jobs)
    ket[jobs] = t
    print("  n_jobs=%d: fit %7.3f s | tang toc %.2fx | hieu qua %.0f%% | AUC %.4f"
          % (jobs, t, ket[1] / t, 100 * (ket[1] / t) / jobs, roc_auc_score(yte, p)))

p1 = do(1)[1]
p4 = do(4)[1]
print("\ngiong het tung bit giua n_jobs=1 va 4: %s" % np.array_equal(p1, p4))
print("sai lech lon nhat %.3e | so hang khac %.1f%% | so hang doi nhan %d"
      % (np.max(np.abs(p1 - p4)), 100.0 * np.mean(p1 != p4),
         int(((p1 > 0.5) != (p4 > 0.5)).sum())))

import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

def du_lieu(n=20000, p=12, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    z = 1.1 * X[:, 0] - 0.8 * X[:, 1] + 0.6 * X[:, 2] * X[:, 3] + 0.4 * np.sin(2 * X[:, 4])
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
Xa, ya = X[:6000], y[:6000]
grid = {"max_depth": [None, 8, 16, 32]}
cfg = [(1, 1), (4, 1), (1, 4), (2, 2), (4, 4), (8, 1), (1, 8)]

def mot(ngoai, trong):
    g = GridSearchCV(RandomForestClassifier(n_estimators=40, min_samples_leaf=8,
                                            n_jobs=trong, random_state=42),
                     grid, cv=3, n_jobs=ngoai, scoring="roc_auc")
    t0 = time.perf_counter(); g.fit(Xa, ya); return time.perf_counter() - t0

for c in cfg:          # khoi dong pool truoc, khong tinh vao lan do dau
    mot(*c)
ket = {}
for vong in range(3):  # 3 vong, xen ke thu tu de bu nhiet do va cache
    for c in (cfg if vong % 2 == 0 else cfg[::-1]):
        ket.setdefault(c, []).append(mot(*c))

base = min(ket[(1, 1)])
print("12 lan fit tren 6000 dong - 3 vong xen ke, pool da khoi dong:")
for c in cfg:
    v = np.array(ket[c])
    print("  ngoai=%d trong=%d: nho nhat %.3f s | lon nhat %.3f s | tang toc %.2fx | bien do %.2f | %2d viec"
          % (c[0], c[1], v.min(), v.max(), base / v.min(), v.max() / v.min(), c[0] * c[1]))

import time
import timeit
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import RandomForestClassifier

def du_lieu(n=20000, p=12, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    z = 1.1 * X[:, 0] - 0.8 * X[:, 1] + 0.6 * X[:, 2] * X[:, 3] + 0.4 * np.sin(2 * X[:, 4])
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
Xtr, ytr, Xte, yte = X[:15000], y[:15000], X[15000:], y[15000:]

def fit_nhieu(n, jobs):
    m = RandomForestClassifier(n_estimators=80, min_samples_leaf=8, n_jobs=jobs, random_state=42)
    with threadpool_limits(limits=1):
        t0 = time.perf_counter(); m.fit(Xtr[:n], ytr[:n]); t1 = time.perf_counter()
    return t1 - t0, m

print("diem cat: tu bao nhieu dong thi 4 worker co loi?")
for n in (500, 2000, 6000, 15000):
    t1, _ = fit_nhieu(n, 1)
    t4, _ = fit_nhieu(n, 4)
    print("  n=%5d: 1 worker %7.4f s | 4 worker %7.4f s | ti le %.2fx" % (n, t1, t4, t1 / t4))

_, m1 = fit_nhieu(15000, 1)
_, m4 = fit_nhieu(15000, 4)
print("\ndo tre predict_proba theo kich thuoc lo:")
for batch in (1, 10, 150, 2000):
    Xb = Xte[:batch]
    t4 = min(timeit.repeat(lambda: m4.predict_proba(Xb), number=1, repeat=5))
    t1 = min(timeit.repeat(lambda: m1.predict_proba(Xb), number=1, repeat=5))
    print("  batch=%4d: n_jobs=1 %7.3f ms | n_jobs=4 %8.3f ms | 4 cham hon %.2f lan"
          % (batch, 1000 * t1, 1000 * t4, t4 / t1))
