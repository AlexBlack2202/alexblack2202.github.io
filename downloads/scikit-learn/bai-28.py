# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-chon-nguong-theo-chi-phi-va-ngan-sach.md
import numpy as np
from sklearn.metrics import confusion_matrix

y_valid = np.array([1, 0, 1, 0, 1, 0])
p_valid = np.array([.9, .8, .6, .4, .3, .1])
budget = 3

print("%-10s %4s %4s %4s %4s %6s %6s %5s"
      % ("nguong", "TP", "FP", "FN", "TN", "cost", "calls", "hop le"))
rows = []
for t in np.r_[1.01, np.unique(p_valid)]:
    pred = (p_valid >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_valid, pred, labels=[0, 1]).ravel()
    cost = int(fp + 4 * fn)
    calls = int(tp + fp)
    rows.append((cost, calls, float(t)))
    print("%-10.2f %4d %4d %4d %4d %6d %6d %5s"
          % (t, tp, fp, fn, tn, cost, calls, calls <= budget))
hop_le = [r for r in rows if r[1] <= budget]
best = min(hop_le, key=lambda r: (r[0], r[1], -r[2]))
print("tot nhat (cost, calls, nguong):", best)
p_test = np.array([.85, .55, .2, .15])
y_test = np.array([1, 0, 1, 0])
print("confusion tren test voi nguong %.2f:" % best[2])
print(confusion_matrix(y_test, (p_test >= best[2]).astype(int), labels=[0, 1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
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
Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=0.5, stratify=yrest,
                                      random_state=42)
mo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
p_va, p_te = mo.predict_proba(Xva)[:, 1], mo.predict_proba(Xte)[:, 1]

def chi_phi(p, y, t, c_fn=4.0, c_fp=1.0):
    d = p >= t
    return (c_fn * int((~d & (y == 1)).sum()) + c_fp * int((d & (y == 0)).sum()),
            int(d.sum()))

print("%-9s %10s %8s %10s %8s" % ("nguong", "cost val", "goi val", "cost test", "goi test"))
for t in (0.5, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10):
    a, ka = chi_phi(p_va, yva, t)
    b, kb = chi_phi(p_te, yte, t)
    print("%-9.2f %10.0f %8d %10.0f %8d" % (t, a, ka, b, kb))
print("goi 0 nguoi: cost = 4 x so duong = %.0f (val) va %.0f (test)"
      % (4 * yva.sum(), 4 * yte.sum()))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import TunedThresholdClassifierCV, train_test_split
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

def chi_phi_that(y_true, y_pred, c_fn=4.0, c_fp=1.0):
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    return c_fn * fn + c_fp * fp

X, y = du_lieu()
Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=0.5, stratify=yrest,
                                      random_state=42)
mo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
sap_xep = make_scorer(chi_phi_that, greater_is_better=False)
tuned = TunedThresholdClassifierCV(mo, scoring=sap_xep, cv="prefit", refit=False,
                                   thresholds=200)
tuned.fit(Xva, yva)          # chon nguong tren validation, mo hinh da fit tren train
print("nguong tu dong: %.4f" % tuned.best_threshold_)
print("chi phi tren validation: %.0f | tren test: %.0f"
      % (chi_phi_that(yva, tuned.predict(Xva)), chi_phi_that(yte, tuned.predict(Xte))))
print("khong goi ai tren test: %.0f" % (4 * yte.sum()))
p_te = mo.predict_proba(Xte)[:, 1]
tot_test = min((chi_phi_that(yte, (p_te >= t).astype(int)), t) for t in np.unique(p_te))
print("nguong tot nhat neu chon tren test: %.4f (chi phi %.0f) <- lac quan"
      % (tot_test[1], tot_test[0]))

import timeit
import numpy as np

rng = np.random.default_rng(19)
for n in (10_000, 200_000):
    s = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(s - 2.2)))
    y = (rng.random(n) < p).astype(int)

    def duyet():
        """Chi phi tai moi muc 'goi k nguoi diem cao nhat', tinh bang cong don."""
        thu_tu = np.argsort(-p, kind="stable")
        y_sap = y[thu_tu]
        duong = np.concatenate([[0], np.cumsum(y_sap)])
        am = np.concatenate([[0], np.cumsum(1 - y_sap)])
        return 4 * (y.sum() - duong) + am

    t = min(timeit.repeat(duyet, number=1, repeat=3))
    chi_phi = duyet()
    k_tot = int(np.argmin(chi_phi))
    print("n = %7d | duyet toan bo nguong: %8.1f ms | chi phi thap nhat %7.0f khi goi %6d nguoi (%.1f%%) | chi phi khi goi 0: %.0f"
          % (n, t * 1e3, chi_phi[k_tot], k_tot, 100 * k_tot / n, chi_phi[0]))

import numpy as np

rng = np.random.default_rng(23)
nang_luc = 80
nguong = 0.25
ty_le_topk = 0.15
print("%-5s %7s %13s %10s %10s %8s" % ("ngay", "so khach", "goi (nguong)",
                                       "top-k 80", "top-k 15%", "TP nguong"))
tong = {"nguong": [0, 0], "tuyet_doi": [0, 0], "tuong_doi": [0, 0]}
for ngay in range(1, 31):
    n = int(rng.integers(400, 1100))
    s = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(s - 2.0)))
    y = (rng.random(n) < p).astype(int)
    chon = p >= nguong
    tp_nguong = int((chon & (y == 1)).sum())
    k_td = min(nang_luc, n)
    k_td_idx = np.argsort(-p)[:k_td]
    k_tg = max(1, int(n * ty_le_topk))
    k_tg_idx = np.argsort(-p)[:k_tg]
    tong["nguong"][0] += int(chon.sum())
    tong["nguong"][1] += tp_nguong
    tong["tuyet_doi"][0] += k_td
    tong["tuyet_doi"][1] += int(y[k_td_idx].sum())
    tong["tuong_doi"][0] += k_tg
    tong["tuong_doi"][1] += int(y[k_tg_idx].sum())
    if ngay <= 5:
        print("%-5d %7d %13d %10d %10d %8d"
              % (ngay, n, int(chon.sum()), k_td, k_tg, tp_nguong))
print("...")
print("%-14s %9s %9s %9s" % ("chinh sach", "goi/ngay", "precision", "TP tong"))
for ten in ("nguong", "tuyet_doi", "tuong_doi"):
    so_goi, tp = tong[ten]
    print("%-14s %9.1f %9.3f %9d" % (ten, so_goi / 30, tp / so_goi, tp))
