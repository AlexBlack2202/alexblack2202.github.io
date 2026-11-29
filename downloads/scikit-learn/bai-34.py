# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-permutation-importance-tren-du-lieu-ngoai-mau.md
import itertools
import numpy as np
from sklearn.metrics import roc_auc_score

cot = np.array([1, 2, 3, 4, 5, 6])
diem = 0.1 * cot                      # mo hinh cho diem tang theo cot

def importance_chinh_xac(y):
    goc = roc_auc_score(y, diem)
    tong, dem = 0.0, 0
    for hv in itertools.permutations(range(6)):
        tong += roc_auc_score(y, diem[list(hv)])
        dem += 1
    return goc, dem, tong / dem, goc - tong / dem

for nhan, y in [("cot huu ich", np.array([0, 0, 1, 1, 1, 1])),
                ("cot phan tac", np.array([1, 1, 0, 0, 0, 0]))]:
    goc = roc_auc_score(y, diem)
    print("%-14s AUC goc %.4f | trung binh tren 720 hoan vi %.4f | importance %+.4f"
          % (nhan, goc, importance_chinh_xac(y)[2], importance_chinh_xac(y)[3]))

print("\nnhieu lay mau: cung cot, R lan xao, lap 2000 lan")
y = np.array([0, 0, 1, 1, 1, 1])
goc = roc_auc_score(y, diem)
rng = np.random.default_rng(3)
for R in (5, 8, 30):
    uoc = [goc - np.mean([roc_auc_score(y, diem[rng.permutation(6)])
                          for _ in range(R)]) for _ in range(2000)]
    print("  R=%2d: trung binh %+.4f | do lech %.4f" % (R, np.mean(uoc), np.std(uoc)))
sd1 = np.std([goc - roc_auc_score(y, diem[rng.permutation(6)]) for _ in range(5000)])
for R in (5, 8, 30):
    print("  R=%2d -> sai so chuan ly thuyet %.4f / sqrt(%d) = %.4f"
          % (R, sd1, R, sd1 / np.sqrt(R)))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=300, p_nhieu=30, seed=71):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3 + p_nhieu))
    z = 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.7 * X[:, 2] + rng.normal(0, 1.0, n)
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
for ten_mo, mo in [("rung 200 cay", RandomForestClassifier(n_estimators=200,
                                                          random_state=42, n_jobs=1)),
                   ("logistic", Pipeline([("s", StandardScaler()),
                                          ("m", LogisticRegression(max_iter=1000))]))]:
    mo.fit(Xtr, ytr)
    a_tr = permutation_importance(mo, Xtr, ytr, scoring="roc_auc", n_repeats=10,
                                 random_state=42, n_jobs=1)
    a_te = permutation_importance(mo, Xte, yte, scoring="roc_auc", n_repeats=10,
                                 random_state=42, n_jobs=1)
    print("\n%s | AUC train %.4f | AUC test %.4f" % (ten_mo,
          roc_auc_score(ytr, mo.predict_proba(Xtr)[:, 1]),
          roc_auc_score(yte, mo.predict_proba(Xte)[:, 1])))
    print("  3 cot that  tren train: %s" % np.round(a_tr.importances_mean[:3], 4).tolist())
    print("  3 cot that  tren test : %s" % np.round(a_te.importances_mean[:3], 4).tolist())
    print("  30 cot nhieu tren train: tb %.4f | lon nhat %.4f"
          % (a_tr.importances_mean[3:].mean(), a_tr.importances_mean[3:].max()))
    print("  30 cot nhieu tren test : tb %.4f | lon nhat %.4f"
          % (a_te.importances_mean[3:].mean(), a_te.importances_mean[3:].max()))
    print("  tong importance: train cot that %.4f vs cot nhieu %.4f"
          % (a_tr.importances_mean[:3].sum(), a_tr.importances_mean[3:].sum()))
    print("                   test  cot that %.4f vs cot nhieu %.4f"
          % (a_te.importances_mean[:3].sum(), a_te.importances_mean[3:].sum()))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(71)
n = 1200
X = rng.normal(size=(n, 4))
z = 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.7 * X[:, 2] + rng.normal(0, 1.0, n)
y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X2 = np.column_stack([X, X[:, 0]])          # them mot ban sao cua x0
ten = ["x0", "x1", "x2", "x3_nhieu", "x0_ban_sao"]
Xtr, Xte, ytr, yte = train_test_split(X2, y, test_size=0.3, stratify=y, random_state=42)
mo = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1).fit(Xtr, ytr)
a = permutation_importance(mo, Xte, yte, scoring="roc_auc", n_repeats=10,
                           random_state=42, n_jobs=1)
print("khi co BAN SAO cua x0 (AUC test %.4f):"
      % roc_auc_score(yte, mo.predict_proba(Xte)[:, 1]))
for i, t in enumerate(ten):
    print("  %-12s %.4f +- %.4f" % (t, a.importances_mean[i], a.importances_std[i]))

Xtr1, Xte1 = Xtr[:, :4], Xte[:, :4]
mo1 = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1).fit(Xtr1, ytr)
a1 = permutation_importance(mo1, Xte1, yte, scoring="roc_auc", n_repeats=10,
                            random_state=42, n_jobs=1)
print("\nkhi KHONG co ban sao (AUC test %.4f):"
      % roc_auc_score(yte, mo1.predict_proba(Xte1)[:, 1]))
for i, t in enumerate(ten[:4]):
    print("  %-12s %.4f +- %.4f" % (t, a1.importances_mean[i], a1.importances_std[i]))

import timeit
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(71)
n = 2000
X = rng.normal(size=(n, 20))
z = (1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.7 * X[:, 2] + 0.5 * X[:, 3]
     + rng.normal(0, 1.0, n))
y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
mo = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1).fit(X, y)
print("20 cot, rung 100 cay, n=%d" % n)

def dem_xao():
    permutation_importance(mo, X, y, scoring="roc_auc", n_repeats=10,
                           random_state=42, n_jobs=1)

t1 = min(timeit.repeat(dem_xao, number=1, repeat=2))
print("  permutation_importance: 20 cot x 10 lan xao = 200 lan du doan, 0 lan fit | %.2f giay"
      % t1)

def bo_cot():
    for j in range(20):
        cot = [c for c in range(20) if c != j]
        m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
        m.fit(X[:, cot], y)
        roc_auc_score(y, m.predict_proba(X[:, cot])[:, 1])

t2 = min(timeit.repeat(bo_cot, number=1, repeat=2))
print("  bo tung cot (drop-column): 20 lan FIT lai           | %.2f giay | gap %.1f lan"
      % (t2, t2 / t1))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

def du_lieu(n=2000, p=20, seed=73):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    z = (1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.7 * X[:, 2] + 0.5 * X[:, 3]
         + rng.normal(0, 1.0, n))
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

def hoc(cot):
    m = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1)
    m.fit(Xtr[:, cot], ytr)
    return roc_auc_score(yte, m.predict_proba(Xte[:, cot])[:, 1])

mo = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1).fit(Xtr, ytr)
a = permutation_importance(mo, Xte, yte, scoring="roc_auc", n_repeats=20,
                           random_state=42, n_jobs=1)
thu_tu = np.argsort(-a.importances_mean)
goc = roc_auc_score(yte, mo.predict_proba(Xte)[:, 1])
print("AUC test voi du 20 cot: %.4f" % goc)
print("%-26s %8s %10s %12s" % ("bo di", "AUC test", "thay doi", "tong importance"))
for so_bo, nhan in [(12, "12 cot it quan trong nhat"), (16, "16 cot it quan trong nhat")]:
    giu = sorted(thu_tu[:20 - so_bo])
    bo = sorted(thu_tu[20 - so_bo:])
    auc = hoc(giu)
    print("%-26s %8.4f %+10.4f %12.4f"
          % (nhan, auc, auc - goc, a.importances_mean[bo].sum()))
print("\nimportance 4 cot that:", np.round(a.importances_mean[[0, 1, 2, 3]], 4).tolist())
print("importance 16 cot nhieu: tong %.4f | lon nhat %.4f"
      % (a.importances_mean[4:].sum(), a.importances_mean[4:].max()))
print("xep hang 4 cot that trong 20: %s"
      % [int(np.where(thu_tu == j)[0][0]) + 1 for j in (0, 1, 2, 3)])
