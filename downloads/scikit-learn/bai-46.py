# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-du-an-khach-quay-lai-pipeline-va-chinh-sach.md
import numpy as np

# 1) chi phi cua mot chinh sach tren 5 khach
nhan = np.array([1, 0, 1, 1, 0])          # co quay lai (1) hay khong (0)
goi = np.array([1, 1, 0, 1, 0])           # chinh sach co goi (1) hay khong
C_FP, C_FN = 1.0, 4.0
fp = int(((goi == 1) & (nhan == 0)).sum())
fn = int(((goi == 0) & (nhan == 1)).sum())
tp = int(((goi == 1) & (nhan == 1)).sum())
print("TP %d FP %d FN %d -> L = %d*%.0f + %d*%.0f = %.1f"
      % (tp, fp, fn, fp, C_FP, fn, C_FN, fp * C_FP + fn * C_FN))

# 2) nguong hoa von: goi khi p_tang_them * v > c
gia_tri, chi_phi = 17.0, 1.0
print("\nnguong hoa von p > c/v = %.3f / %.3f = %.4f" % (chi_phi, gia_tri, chi_phi / gia_tri))
for p in (0.02, 0.047, 0.06, 0.10):
    lai = p * gia_tri - chi_phi
    print("  p_tang_them=%.3f -> lai moi cuoc goi %+6.3f nghin (%s)"
          % (p, lai, "dang goi" if lai > 0 else "khong dang"))

# 3) suc chua: chon top-k theo diem, so sanh voi nguong
diem = np.array([0.91, 0.83, 0.77, 0.62, 0.55, 0.41, 0.33, 0.12])
nhan2 = np.array([1, 1, 0, 1, 0, 1, 0, 0])
for k in (2, 4, 6, 8):
    sel = np.zeros(len(diem), bool); sel[np.argsort(-diem)[:k]] = True
    f = int((sel & (nhan2 == 0)).sum()); n = int((~sel & (nhan2 == 1)).sum())
    print("  goi top %d: FP %d FN %d -> L %.0f" % (k, f, n, f * C_FP + n * C_FN))

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score

def khach_hang(n=8000, seed=42):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(3.2, n).astype(float)
    recency = rng.gamma(2.0, 14.0, n)
    spend = rng.lognormal(2.6, 0.7, n)
    z = 0.45 * orders - 0.055 * recency + 0.75 * np.log1p(spend) - 2.1
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.column_stack([orders, recency, spend]), y

X, y = khach_hang()
idx = np.arange(len(y))
rest, te = train_test_split(idx, test_size=.25, random_state=42, stratify=y)
tr, va = train_test_split(rest, test_size=.3, random_state=43, stratify=y[rest])
C_FN = 4.0
print("train %d | valid %d | test %d | suc chua 40%% valid = %d"
      % (len(tr), len(va), len(te), int(.4 * len(va))))

m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
pv = m.predict_proba(X[va])[:, 1]
pt = m.predict_proba(X[te])[:, 1]

chon = []
for th in np.r_[1.01, np.unique(pv)]:
    tn, fp, fn, tp = confusion_matrix(y[va], pv >= th, labels=[0, 1]).ravel()
    if tp + fp <= int(.4 * len(va)):
        chon.append((int(fp + C_FN * fn), int(tp + fp), float(th)))
best = min(chon, key=lambda z: (z[0], z[1], -z[2]))
print("valid chon: cost %d | goi %d (%.1f%%) | nguong %.6f"
      % (best[0], best[1], 100 * best[1] / len(va), best[2]))

tn, fp, fn, tp = confusion_matrix(y[te], pt >= best[2], labels=[0, 1]).ravel()
print("test: cost %d | goi %d (%.1f%%) | TP %d FP %d FN %d"
      % (fp + C_FN * fn, tp + fp, 100 * (tp + fp) / len(te), tp, fp, fn))
print("test AUC %.4f" % roc_auc_score(y[te], pt))
for ten, kv in (("khong goi ai", np.zeros(len(te), bool)), ("goi het", np.ones(len(te), bool))):
    tn, fp, fn, tp = confusion_matrix(y[te], kv, labels=[0, 1]).ravel()
    print("  %-14s cost %d | goi %d" % (ten, fp + C_FN * fn, tp + fp))

m2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
m2.fit(X[np.concatenate([tr, va])], y[np.concatenate([tr, va])])
pt2 = m2.predict_proba(X[te])[:, 1]
tn, fp, fn, tp = confusion_matrix(y[te], pt2 >= best[2], labels=[0, 1]).ravel()
print("\nrefit tren tr+va, giu nguong cu: cost %d | goi %d | AUC %.4f"
      % (fp + C_FN * fn, tp + fp, roc_auc_score(y[te], pt2)))

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

def khach_hang(n=8000, seed=42):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(3.2, n).astype(float)
    recency = rng.gamma(2.0, 14.0, n)
    spend = rng.lognormal(2.6, 0.7, n)
    z = 0.45 * orders - 0.055 * recency + 0.75 * np.log1p(spend) - 2.1
    p_tu_nhien = 1 / (1 + np.exp(-z))
    y0 = (rng.random(n) < p_tu_nhien).astype(int)
    z2 = -1.35 + 0.35 * orders - 0.02 * recency
    thuyet_phuc = rng.random(n) < (1 / (1 + np.exp(-z2))) * 0.35
    y1 = np.maximum(y0, thuyet_phuc.astype(int))
    return np.column_stack([orders, recency, spend]), y0, y1, spend

X, y0, y1, sp = khach_hang()
idx = np.arange(len(y0))
trva, te = train_test_split(idx, test_size=.25, random_state=42, stratify=y0)
tri = train_test_split(trva, test_size=.3, random_state=43, stratify=y0[trva])[0]
GOI, GIA = 1.0, 1.0
print("n=%d | quay lai tu nhien %.3f | neu goi het %.3f | thuyet phuc duoc %d (%.1f%%)"
      % (len(y0), y0.mean(), y1.mean(), (y1 - y0).sum(), 100 * (y1 - y0).mean()))

# chi huan luyen tren y0: nhan "quay lai" ma khong biet co duoc goi hay khong
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tri], y0[tri])
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=10, random_state=42,
                            n_jobs=1).fit(X[tri], y0[tri])
pt_lr = lr.predict_proba(X[te])[:, 1]
pt_rf = rf.predict_proba(X[te])[:, 1]
print("AUC tren test: LogReg %.4f | RandomForest %.4f"
      % (roc_auc_score(y0[te], pt_lr), roc_auc_score(y0[te], pt_rf)))

def loi_nhuan(sel, i):
    return float((sp[i][sel] * (y1[i][sel] - y0[i][sel])).sum() - GOI * len(sel))

rng = np.random.default_rng(0)
oracle = (y1[te] - y0[te]) * sp[te] - GOI
print("\nloi nhuan tang them tren %d khach test (nghin dong):" % len(te))
print("  k%%   ngau nhien    LogReg       RF      oracle-uplift")
for k in (0.05, 0.10, 0.20, 0.40, 1.0):
    n_sel = int(k * len(te))
    rand = np.mean([loi_nhuan(np.argsort(-rng.random(len(te)))[:n_sel], te) for _ in range(5)])
    print("  %3.0f  %10.1f  %9.1f  %9.1f  %10.1f"
          % (100 * k, rand, loi_nhuan(np.argsort(-pt_lr)[:n_sel], te),
             loi_nhuan(np.argsort(-pt_rf)[:n_sel], te),
             float(np.sort(oracle)[::-1][:n_sel].sum())))

sel = np.argsort(-pt_lr)[:int(0.10 * len(te))]
print("\ntop 10%% theo LogReg: %d nguoi | quay lai tu nhien %d | thuyet phuc duoc %d"
      % (len(sel), int(y0[te][sel].sum()), int((y1[te][sel] - y0[te][sel]).sum())))
print("toan bo test:       %d nguoi | quay lai tu nhien %d | thuyet phuc duoc %d"
      % (len(te), int(y0[te].sum()), int((y1[te] - y0[te]).sum())))

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

def khach_hang(n=8000, seed=42):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(3.2, n).astype(float)
    recency = rng.gamma(2.0, 14.0, n)
    spend = rng.lognormal(2.6, 0.7, n)
    z = 0.45 * orders - 0.055 * recency + 0.75 * np.log1p(spend) - 2.1
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.column_stack([orders, recency, spend]), y

X, y = khach_hang()
idx = np.arange(len(y))
rest, te = train_test_split(idx, test_size=.25, random_state=42, stratify=y)
tr, va = train_test_split(rest, test_size=.3, random_state=43, stratify=y[rest])
C_FN = 4.0
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
pv = m.predict_proba(X[va])[:, 1]
pt = m.predict_proba(X[te])[:, 1]

print("suc chua | valid cost/goi | test cost/goi | tren 100 khach test")
for cap in (0.10, 0.20, 0.40, 0.60, 0.80, 1.00):
    th = np.quantile(pv, 1 - cap)
    ov = confusion_matrix(y[va], pv >= th, labels=[0, 1]).ravel()
    ot = confusion_matrix(y[te], pt >= th, labels=[0, 1]).ravel()
    cost_v = ov[1] + C_FN * ov[2]; cost_t = ot[1] + C_FN * ot[2]
    print("   %3.0f%%   %6d /%5d   %6d /%5d   %7.1f chi phi / %3.0f cuoc goi"
          % (100 * cap, cost_v, ov[1] + ov[3], cost_t, ot[1] + ot[3],
             cost_t * 100 / len(te), 100 * (ot[1] + ot[3]) / len(te)))
tn, fp, fn, tp = confusion_matrix(y[te], np.zeros(len(te)), labels=[0, 1]).ravel()
print("\nkhong goi ai: %d | goi het: %d"
      % (fp + C_FN * fn, int((1 - y[te]).sum())))
