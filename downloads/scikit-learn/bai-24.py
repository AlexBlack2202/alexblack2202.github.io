# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-random-forest-bootstrap-va-out-of-bag.md
import math
import random

print("%-6s %10s %10s" % ("n", "(1-1/n)^n", "e^-1"))
for n in (4, 10, 100, 1000):
    print("%-6d %10.4f %10.4f" % (n, (1 - 1 / n) ** n, math.exp(-1)))

random.seed(1)
for p in (0.30, 0.40):
    for kieu in ("doc lap", "cung sai"):
        sai = 0
        for _ in range(2000):
            if kieu == "doc lap":
                phieu = [random.random() < p for _ in range(101)]
            else:
                chung = random.random() < p          # ca hoi cung sai mot kieu
                phieu = ([True] * 101 if chung
                         else [random.random() < 0.02 for _ in range(101)])
            sai += sum(phieu) > 50
        print("p sai %.2f | %-9s -> hoi sai %.4f" % (p, kieu, sai / 2000))

import warnings
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n=1500, seed=29):
    """Bon dac trung, tin hieu co nguong va mot tuong tac; nhieu vua phai."""
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    diem_tich = rng.integers(0, 100, n).astype(float)      # cot nhieu, khong lien quan
    z = (1.3 * (so_don > 6) + 1.1 * (ngay < 20) - 0.9 * (chi_tieu > 500)
         + 1.2 * ((so_don > 6) & (ngay < 20)) + rng.normal(0.0, 0.6, n) - 1.4)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu, diem_tich]), y

X, y = du_lieu()
print("so hang", len(y), "| ty le lop 1 %.3f" % float(y.mean()))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
rung = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_features="sqrt",
                              oob_score=True, n_jobs=1, random_state=42).fit(Xtr, ytr)
print("OOB accuracy        %.4f" % rung.oob_score_)
print("test accuracy       %.4f" % accuracy_score(yte, rung.predict(Xte)))
print("test balanced acc   %.4f" % balanced_accuracy_score(yte, rung.predict(Xte)))
print("so cay %d | do sau trung binh %.1f"
      % (len(rung.estimators_), float(np.mean([c.get_depth() for c in rung.estimators_]))))

print("%-10s %-32s %8s %8s" % ("so cay", "OOB 3 seed", "trung binh", "do lech"))
for so_cay in (10, 50, 200):
    diem = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in (1, 2, 3):
            r = RandomForestClassifier(n_estimators=so_cay, min_samples_leaf=5,
                                       oob_score=True, n_jobs=1,
                                       random_state=seed).fit(Xtr, ytr)
            diem.append(r.oob_score_)
    print("%-10d %-32s %8.4f %8.4f"
          % (so_cay, np.round(diem, 4).tolist(), float(np.mean(diem)), float(np.std(diem))))

cay = DecisionTreeClassifier(min_samples_leaf=5, random_state=42).fit(Xtr, ytr)
print("mot cay: train %.4f | test %.4f"
      % (balanced_accuracy_score(ytr, cay.predict(Xtr)),
         balanced_accuracy_score(yte, cay.predict(Xte))))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

def du_lieu(n=1500, seed=29):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    diem_tich = rng.integers(0, 100, n).astype(float)
    z = (1.3 * (so_don > 6) + 1.1 * (ngay < 20) - 0.9 * (chi_tieu > 500)
         + 1.2 * ((so_don > 6) & (ngay < 20)) + rng.normal(0.0, 0.6, n) - 1.4)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu, diem_tich]), y

X, y = du_lieu()
ten = ["so_don", "ngay", "chi_tieu", "diem_tich (nhieu)"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
rung = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=1,
                              random_state=42).fit(Xtr, ytr)
print("feature_importances_:",
      dict(zip(ten, np.round(rung.feature_importances_, 3).tolist())))
pm = permutation_importance(rung, Xte, yte, n_repeats=10, random_state=42, n_jobs=1)
print("permutation (giam accuracy tren test):")
for i in np.argsort(-pm.importances_mean):
    print("   %-18s %.4f +- %.4f" % (ten[i], pm.importances_mean[i], pm.importances_std[i]))

print("%-16s %8s %8s" % ("max_features", "OOB", "do sau TB"))
for mf in (1, 2, 4):
    r = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_features=mf,
                               oob_score=True, n_jobs=1, random_state=42).fit(Xtr, ytr)
    print("%-16d %8.4f %8.1f"
          % (mf, r.oob_score_, float(np.mean([c.get_depth() for c in r.estimators_]))))

import timeit
import warnings
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def du_lieu(n=1500, seed=29):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    diem_tich = rng.integers(0, 100, n).astype(float)
    z = (1.3 * (so_don > 6) + 1.1 * (ngay < 20) - 0.9 * (chi_tieu > 500)
         + 1.2 * ((so_don > 6) & (ngay < 20)) + rng.normal(0.0, 0.6, n) - 1.4)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu, diem_tich]), y

X, y = du_lieu()
print("%-10s %-32s %8s" % ("so cay", "OOB (TB 3 seed)", "do lech"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for so in (5, 20, 100, 400):
        d = []
        for seed in (1, 2, 3):
            r = RandomForestClassifier(n_estimators=so, min_samples_leaf=5,
                                       oob_score=True, n_jobs=1,
                                       random_state=seed).fit(X, y)
            d.append(r.oob_score_)
        print("%-10d %-32s %8.4f" % (so, np.round(d, 4).tolist(), float(np.std(d))))

Xn, yn = du_lieu(8000, seed=5)
Xq = Xn[:2000]
print("%-8s %-12s %10s %10s" % ("so cay", "n_jobs", "fit (ms)", "predict (ms)"))
for so in (50, 200):
    for nj in (1, 4):
        t1 = min(timeit.repeat(
            lambda: RandomForestClassifier(n_estimators=so, n_jobs=nj,
                                           random_state=42).fit(Xn, yn),
            number=1, repeat=2))
        r = RandomForestClassifier(n_estimators=so, n_jobs=nj,
                                   random_state=42).fit(Xn, yn)
        t2 = min(timeit.repeat(lambda: r.predict(Xq), number=1, repeat=2))
        print("%-8d %-12d %9.0fms %9.1fms" % (so, nj, t1 * 1e3, t2 * 1e3))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n=1200, seed=19):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    z = (1.4 * (so_don > 6) + 0.9 * (ngay < 20) - 0.6 * (chi_tieu > 500)
         + rng.normal(0.0, 0.8, n) - 0.4)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu]), y

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
print("huan luyen %d | test %d" % (len(Xtr), len(Xte)))
print("%-30s %8s %8s %8s" % ("mo hinh", "train", "test", "chenh"))
for ten, mo in [
    ("mot cay (mac dinh)", DecisionTreeClassifier(random_state=42)),
    ("mot cay (do sau 3, la >= 10)",
     DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42)),
    ("rung 200 cay (la >= 10)",
     RandomForestClassifier(n_estimators=200, min_samples_leaf=10, n_jobs=1,
                            random_state=42)),
    ("logistic co chuan hoa",
     make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
]:
    mo.fit(Xtr, ytr)
    tr = balanced_accuracy_score(ytr, mo.predict(Xtr))
    te = balanced_accuracy_score(yte, mo.predict(Xte))
    print("%-30s %8.4f %8.4f %+8.4f" % (ten, tr, te, te - tr))

def du_lieu_can_bang(n=800, seed=23):
    """Hai cot co suc manh bang nhau: tin hieu nam o tong cua chung."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    y = (1.0 * X[:, 0] + 1.0 * X[:, 1] + rng.normal(0.0, 0.9, n) > 0).astype(int)
    return X, y

Xc, yc = du_lieu_can_bang()
ten_cot = ["x1", "x2"]
goc, trong_so = [], []
rng = np.random.default_rng(7)
for _ in range(30):
    giu = rng.random(len(yc)) > 0.05
    Xp, yp = Xc[giu], yc[giu].copy()
    doi = rng.random(len(yp)) < 0.02
    yp[doi] = 1 - yp[doi]
    cay = DecisionTreeClassifier(max_depth=2, min_samples_leaf=5,
                                 random_state=42).fit(Xp, yp)
    goc.append(ten_cot[cay.tree_.feature[0]])
    r = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=42).fit(Xp, yp)
    trong_so.append(r.feature_importances_[0])
gia_tri, dem = np.unique(goc, return_counts=True)
print("mot cay, cot o nut goc:", dict(zip(gia_tri.tolist(), dem.tolist())))
print("rung 100 cay, importance cua x1: trung binh %.3f | do lech %.3f | tu %.3f den %.3f"
      % (float(np.mean(trong_so)), float(np.std(trong_so)),
         min(trong_so), max(trong_so)))
