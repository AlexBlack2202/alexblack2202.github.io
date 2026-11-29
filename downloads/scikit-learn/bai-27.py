# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-du-lieu-lech-lop-va-class-weight.md
def trong_so_balanced(dem, n_lop=2):
    n = sum(dem)
    return [n / (n_lop * c) for c in dem]

for dem in ([90, 10], [99, 1], [70, 30], [50, 50]):
    w = trong_so_balanced(dem)
    print("%-10s -> w = %s | tong trong so moi lop: %s"
          % (dem, [round(x, 4) for x in w],
             [round(wi * ci, 1) for wi, ci in zip(w, dem)]))

n = 100
print("\nluon doan 0 voi 90/10:")
print("  accuracy          %.4f" % (90 / n))
print("  recall lop 1      %.4f" % 0.0)
print("  balanced acc      %.4f" % ((90 / 90 + 0 / 10) / 2))
print("  average precision %.4f" % (10 / n))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

def du_lieu(n=3000, seed=41, ty_le=0.10):
    """Khoang 10% khach quay lai. Chinh he so tu do de ty le lop dung 10%
    ma khong pha quan he giua X va y."""
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    z0 = (1.1 * (so_don > 6) + 0.8 * (ngay < 20) + 1.5 * chi_tieu / 1000
          + rng.normal(0.0, 1.2, n))
    thap, cao = -12.0, 12.0
    for _ in range(60):                       # tim he so tu do cho ty le 10%
        giua = (thap + cao) / 2
        if (1 / (1 + np.exp(-(z0 + giua)))).mean() > ty_le:
            cao = giua
        else:
            thap = giua
    p = 1 / (1 + np.exp(-(z0 + giua)))
    y = (rng.random(n) < p).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu]), y

X, y = du_lieu()
print("so hang %d | so khach quay lai %d (%.1f%%)" % (len(y), y.sum(), 100 * y.mean()))
w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
print("trong so balanced:", np.round(w, 3).tolist(), "| w1/w0 = %.2f" % (w[1] / w[0]))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
print("%-10s %8s %8s %8s %8s %8s %8s"
      % ("weight", "bal.acc", "AP", "recall", "prec", "so chon", "do chon"))
for weight in (None, "balanced"):
    mo = make_pipeline(StandardScaler(),
                       LogisticRegression(class_weight=weight, max_iter=1000)).fit(Xtr, ytr)
    du_doan = mo.predict(Xte)
    print("%-10s %8.4f %8.4f %8.4f %8.4f %8d %7.2f%%"
          % (str(weight), balanced_accuracy_score(yte, du_doan),
             average_precision_score(yte, mo.predict_proba(Xte)[:, 1]),
             recall_score(yte, du_doan), precision_score(yte, du_doan, zero_division=0),
             int(du_doan.sum()), 100 * du_doan.mean()))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=3000, seed=41, ty_le=0.10):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    z0 = (1.1 * (so_don > 6) + 0.8 * (ngay < 20) + 1.5 * chi_tieu / 1000
          + rng.normal(0.0, 1.2, n))
    thap, cao = -12.0, 12.0
    for _ in range(60):
        giua = (thap + cao) / 2
        if (1 / (1 + np.exp(-(z0 + giua)))).mean() > ty_le:
            cao = giua
        else:
            thap = giua
    p = 1 / (1 + np.exp(-(z0 + giua)))
    return np.column_stack([so_don, ngay, chi_tieu]), (rng.random(n) < p).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
mo_khong = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
mo_can = make_pipeline(StandardScaler(),
                       LogisticRegression(class_weight="balanced",
                                          max_iter=1000)).fit(Xtr, ytr)
p_khong = mo_khong.predict_proba(Xte)[:, 1]
p_can = mo_can.predict_proba(Xte)[:, 1]
print("AUC  khong/co trong so: %.4f / %.4f"
      % (roc_auc_score(yte, p_khong), roc_auc_score(yte, p_can)))
print("AP   khong/co trong so: %.4f / %.4f"
      % (average_precision_score(yte, p_khong), average_precision_score(yte, p_can)))
print("xac suat trung binh   : %.4f / %.4f | ty le lop 1 trong test: %.4f"
      % (p_khong.mean(), p_can.mean(), yte.mean()))
print("tuong quan hang (Spearman) giua hai bo diem: %.4f"
      % np.corrcoef(p_khong.argsort().argsort(), p_can.argsort().argsort())[0, 1])

so_chon = int(mo_can.predict(Xte).sum())
nguong = np.sort(p_khong)[::-1][so_chon - 1]
print("mo hinh co trong so chon %d khach (%.1f%%) | nguong tuong duong o mo hinh khong trong so: %.4f"
      % (so_chon, 100 * so_chon / len(yte), nguong))
print("hai tap duoc chon trung nhau: %d / %d khach"
      % (int(((p_khong >= nguong) & (mo_can.predict(Xte) == 1)).sum()), so_chon))

import timeit
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(7)
n = 40000
X = rng.normal(size=(n, 10))
y = (rng.random(n) < 0.08).astype(int)          # 8% lop hiem
print("so hang %d | ty le lop 1 %.3f" % (n, y.mean()))
print("%-34s %10s %8s" % ("cach xu ly", "fit (ms)", "so hang"))
for ten, Xd, yd, kw in [
    ("khong trong so", X, y, {}),
    ("class_weight='balanced'", X, y, {"class_weight": "balanced"}),
    ("nhan ban lop hiem len 50-50", None, None, {}),
]:
    if Xd is None:
        idx1 = np.flatnonzero(y == 1)
        idx0 = np.flatnonzero(y == 0)
        lap = rng.choice(idx1, size=len(idx0) - len(idx1), replace=True)
        Xd = np.vstack([X, X[lap]])
        yd = np.concatenate([y, y[lap]])
    mo = lambda: make_pipeline(StandardScaler(),
                               LogisticRegression(max_iter=200, **kw)).fit(Xd, yd)
    t = min(timeit.repeat(mo, number=1, repeat=2))
    print("%-34s %9.0fms %8d" % (ten, t * 1e3, len(yd)))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=3000, seed=41, ty_le=0.10):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    z0 = (1.1 * (so_don > 6) + 0.8 * (ngay < 20) + 1.5 * chi_tieu / 1000
          + rng.normal(0.0, 1.2, n))
    thap, cao = -12.0, 12.0
    for _ in range(60):
        giua = (thap + cao) / 2
        if (1 / (1 + np.exp(-(z0 + giua)))).mean() > ty_le:
            cao = giua
        else:
            thap = giua
    p = 1 / (1 + np.exp(-(z0 + giua)))
    return np.column_stack([so_don, ngay, chi_tieu]), (rng.random(n) < p).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
ngan_sach = 0.10
print("test co %d khach, %d nguoi quay lai (%.1f%%) | ngan sach goi %d khach"
      % (len(yte), yte.sum(), 100 * yte.mean(), int(len(yte) * ngan_sach)))
print("%-44s %7s %8s %8s %8s" % ("cach chon", "so goi", "recall", "prec", "lift"))
for ten, weight in (("khong trong so", None), ("class_weight='balanced'", "balanced")):
    mo = make_pipeline(StandardScaler(),
                       LogisticRegression(class_weight=weight, max_iter=1000)).fit(Xtr, ytr)
    p = mo.predict_proba(Xte)[:, 1]
    for cach in ("nguong 0.5", "ngan sach 10%"):
        if cach == "nguong 0.5":
            chon = p >= 0.5
        else:
            k = int(len(yte) * ngan_sach)
            nguong = np.sort(p)[::-1][k - 1]
            chon = p >= nguong
        tp = int((chon & (yte == 1)).sum())
        print("%-44s %7d %8.4f %8.4f %8.2f"
              % ("%s, %s" % (ten, cach), int(chon.sum()), tp / yte.sum(),
                 tp / max(1, chon.sum()), (tp / max(1, chon.sum())) / yte.mean()))
    print("   AP %.4f | bal.acc @0.5 %.4f"
          % (average_precision_score(yte, p), balanced_accuracy_score(yte, p >= 0.5)))
