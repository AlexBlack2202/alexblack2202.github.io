# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-giam-sat-drift-va-nghiem-thu-mo-hinh.md
import math
import numpy as np

tham_chieu = np.array([0.25, 0.25, 0.25, 0.25])
lo_moi = np.array([0.10, 0.20, 0.30, 0.40])
tv = 0.5 * np.abs(tham_chieu - lo_moi).sum()
psi = ((tham_chieu - lo_moi) * np.log(tham_chieu / lo_moi)).sum()
print("chenh lech tung bin:", np.round(np.abs(tham_chieu - lo_moi), 4).tolist())
print("TV  = 0.5 * %.4f = %.4f" % (np.abs(tham_chieu - lo_moi).sum(), tv))
print("PSI = %.4f" % psi)

# nhieu nen cua TV khi KHONG co gi doi, theo co lo
rng = np.random.default_rng(0)
for n in (100, 500, 2000):
    a = rng.lognormal(2.6, 0.7, n)
    tvs = []
    for _ in range(200):
        i = rng.permutation(n)
        A, B = a[i[:n // 2]], a[i[n // 2:]]
        e = np.quantile(A, np.linspace(0, 1, 11)); e[0] -= 1e-9; e[-1] += 1e-9
        pa = np.histogram(A, bins=e)[0] / len(A)
        pb = np.histogram(B, bins=e)[0] / len(B)
        tvs.append(0.5 * np.abs(pa - pb).sum())
    tvs = np.array(tvs)
    print("n=%5d: TV trung binh %.4f | p95 %.4f | bao dong sai voi nguong 0,15: %.1f%%"
          % (n, tvs.mean(), np.quantile(tvs, 0.95), 100 * (tvs > 0.15).mean()))

# sai so cua AUC khi chi mot phan nhan da chin
aucs = np.array([0.7400, 0.7393, 0.7398])
for frac, sd in ((0.10, 0.0223), (0.30, 0.0123), (0.60, 0.0066)):
    print("nhan chin %.0f%%: sd(AUC) %.4f -> khoang 90%% rong %.4f" % (100 * frac, sd, 2 * 1.645 * sd))

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

def khach(n=4000, seed=42, hieu_ung_khac=0.0):
    rng = np.random.default_rng(seed)
    o = rng.poisson(3.2, n).astype(float)
    r = rng.gamma(2.0, 14.0, n)
    s = rng.lognormal(2.6, 0.7, n)
    c = rng.integers(0, 3, n)
    z = 0.45 * o - 0.055 * r + 0.75 * np.log1p(s) - 2.1
    z = z + hieu_ung_khac * (c == 2) * np.log1p(s)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.column_stack([o, r, s]), y, c

def tv(a, b, bins=10):
    e = np.quantile(a, np.linspace(0, 1, bins + 1)); e[0] -= 1e-9; e[-1] += 1e-9
    pa = np.histogram(a, bins=e)[0] / len(a)
    pb = np.histogram(b, bins=e)[0] / len(b)
    return float(0.5 * np.abs(pa - pb).sum())

Xref, yref, cref = khach(4000, 42)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xref, yref)
print("tham chieu: n=%d | ty le quay lai %.3f | AUC %.4f"
      % (len(yref), yref.mean(), roc_auc_score(yref, model.predict_proba(Xref)[:, 1])))

Xnew, ynew, cnew = khach(4000, 43)
# tang 1: hop dong dau vao
COT = ["orders", "recency", "spend"]
loi = []
if Xnew.shape[1] != len(COT): loi.append("so cot")
if not np.isfinite(Xnew).all(): loi.append("gia tri khong huu han")
if (Xnew < 0).any(): loi.append("gia tri am")
print("tang 1 hop dong:", "OK" if not loi else "TU CHOI: %s" % loi)

# tang 2: phan phoi dac trung + nguong dong tu bootstrap
for j, ten in enumerate(COT):
    t = tv(Xref[:, j], Xnew[:, j])
    rng = np.random.default_rng(1)
    boot = []
    for _ in range(100):
        i = rng.permutation(len(Xref))
        boot.append(tv(Xref[i[:2000], j], Xref[i[2000:], j]))
    print("  tang 2 %-8s TV %.4f | nguong p95 %.4f | vuot: %s"
          % (ten, t, np.quantile(boot, 0.95), t > np.quantile(boot, 0.95)))

# tang 3: chat luong (chi co khi nhan chin)
p = model.predict_proba(Xnew)[:, 1]
print("tang 3 chi so diem: TB %.4f | sd %.4f" % (p.mean(), p.std()))
print("tang 3 khi nhan chin: AUC %.4f | Brier %.4f"
      % (roc_auc_score(ynew, p), brier_score_loss(ynew, p)))

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

def khach(n=4000, seed=42, he_so_nen=0.75, hieu_ung_khac=0.0):
    rng = np.random.default_rng(seed)
    o = rng.poisson(3.2, n).astype(float)
    r = rng.gamma(2.0, 14.0, n)
    s = rng.lognormal(2.6, 0.7, n)
    c = rng.integers(0, 3, n)
    z = 0.45 * o - 0.055 * r + he_so_nen * np.log1p(s) - 2.1
    z = z + hieu_ung_khac * (c == 2) * np.log1p(s)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.column_stack([o, r, s]), y, c

def tv(a, b, bins=10):
    e = np.quantile(a, np.linspace(0, 1, bins + 1)); e[0] -= 1e-9; e[-1] += 1e-9
    pa = np.histogram(a, bins=e)[0] / len(a)
    pb = np.histogram(b, bins=e)[0] / len(b)
    return float(0.5 * np.abs(pa - pb).sum())

Xr, yr, _ = khach(4000, 42)
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xr, yr)
auc_ref = roc_auc_score(yr, m.predict_proba(Xr)[:, 1])

def bao(ten, X, y):
    p = m.predict_proba(X)[:, 1]
    print("  %-36s TV %.4f | diem TB %.4f | AUC %.4f (dAUC %+.4f) | Brier %.4f"
          % (ten, tv(Xr[:, 2], X[:, 2]), p.mean(), roc_auc_score(y, p),
             roc_auc_score(y, p) - auc_ref, brier_score_loss(y, p)))

print("tham chieu: AUC %.4f" % auc_ref)
X1, y1, _ = khach(4000, 43)
bao("A) lo moi, khong doi gi", X1, y1)
X2 = X1.copy(); X2[:, 2] *= 1.8
bao("B) chi doi X: spend x1.8", X2, y1)
X3, y3, _ = khach(4000, 44, hieu_ung_khac=-1.5)
bao("C) doi quan he y~X, mot kenh", X3, y3)
X4, y4, _ = khach(4000, 45, he_so_nen=0.0)
bao("D) bo han tac dung cua spend", X4, y4)

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def khach(n=4000, seed=42, hieu_ung_khac=0.0):
    rng = np.random.default_rng(seed)
    o = rng.poisson(3.2, n).astype(float)
    r = rng.gamma(2.0, 14.0, n)
    s = rng.lognormal(2.6, 0.7, n)
    c = rng.integers(0, 3, n)
    z = 0.45 * o - 0.055 * r + 0.75 * np.log1p(s) - 2.1
    z = z + hieu_ung_khac * (c == 2) * np.log1p(s)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.column_stack([o, r, s]), y

Xr, yr = khach(4000, 42)
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xr, yr)
X, y = khach(4000, 44, hieu_ung_khac=-1.5)
p = m.predict_proba(X)[:, 1]
print("AUC khi du nhan: %.4f (n=%d)" % (roc_auc_score(y, p), len(y)))
rng = np.random.default_rng(3)
for frac in (0.10, 0.30, 0.60, 1.00):
    aucs = []
    for _ in range(200):
        k = int(frac * len(y))
        i = rng.choice(len(y), k, replace=False)
        aucs.append(roc_auc_score(y[i], p[i]))
    aucs = np.array(aucs)
    print("  nhan chin %3.0f%% (n=%5d): AUC TB %.4f | sd %.4f | khoang 90%% rong %.4f"
          % (100 * frac, int(frac * len(y)), aucs.mean(), aucs.std(),
             np.quantile(aucs, 0.95) - np.quantile(aucs, 0.05)))
