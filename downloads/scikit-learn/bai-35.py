# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-partial-dependence-va-ice.md
import numpy as np

def diem(recency, spend, a=0.7):
    return a - 0.02 * recency + 0.5 * spend

khach = [(5.0, 0.4), (5.0, 0.0), (5.0, -0.4)]
print("mo hinh cong: diem = 0.7 - 0.02*recency + 0.5*spend")
for r in (5, 20):
    ds = [diem(r, s) for _, s in khach]
    print("  recency %2d: ICE %s | PDP %.2f"
          % (r, [round(d, 2) for d in ds], np.mean(ds)))
print("  moi khach mat dung 0,30 -> ba duong SONG SONG")

def diem2(recency, nhom):
    return 0.5 + 0.04 * (recency - 12.5) * nhom

print("\nmo hinh co TUONG TAC: diem = 0.5 + 0.04*(recency-12.5)*nhom, nhom = +1 / -1")
nhom = [1, 1, -1, -1]
for r in (5, 12.5, 20):
    ds = [diem2(r, g) for g in nhom]
    print("  recency %4.1f: ICE %s | PDP %.2f | do trai %.2f"
          % (r, [round(d, 2) for d in ds], np.mean(ds), max(ds) - min(ds)))

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import partial_dependence
from sklearn.metrics import roc_auc_score

def du_lieu(n=1500, seed=79):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-2, 2, n)
    x1 = rng.normal(size=(n, 2))
    x2 = rng.normal(size=n)
    # tac dong cua x0 DOI DAU theo dau cua x2
    z = 1.8 * x0 * np.sign(x2) + 0.8 * x1[:, 0] + rng.normal(0, 1.0, n)
    return np.column_stack([x0, x1, x2]), (rng.random(n) < 1/(1+np.exp(-z))).astype(int)

X, y = du_lieu()
mo = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                    early_stopping=False, random_state=42).fit(X, y)
print("AUC tren chinh tap hoc: %.4f" % roc_auc_score(y, mo.predict_proba(X)[:, 1]))
tb = partial_dependence(mo, X, [0], grid_resolution=9, kind="average",
                        response_method="predict_proba", method="brute")
rieng = partial_dependence(mo, X, [0], grid_resolution=9, kind="individual",
                           response_method="predict_proba", method="brute")
print("luoi x0:", np.round(tb["grid_values"][0], 2).tolist())
print("PDP    :", np.round(tb["average"][0], 4).tolist())
print("min ICE:", np.round(rieng["individual"][0].min(axis=0), 4).tolist())
print("max ICE:", np.round(rieng["individual"][0].max(axis=0), 4).tolist())
print("do trai ICE theo luoi:", np.round(rieng["individual"][0].max(axis=0)
                                        - rieng["individual"][0].min(axis=0), 4).tolist())
print("PDP bien thien tu dau den cuoi: %+.4f"
      % (tb["average"][0][-1] - tb["average"][0][0]))
print("so duong ICE: %d" % rieng["individual"][0].shape[0])

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import partial_dependence
from sklearn.model_selection import train_test_split

def du_lieu(n=1500, seed=79):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-2, 2, n)
    x1 = rng.normal(size=(n, 2))
    x2 = rng.normal(size=n)
    z = 1.8 * x0 * np.sign(x2) + 0.8 * x1[:, 0] + rng.normal(0, 1.0, n)
    return np.column_stack([x0, x1, x2]), (rng.random(n) < 1/(1+np.exp(-z))).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
mo = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                    early_stopping=False, random_state=42).fit(Xtr, ytr)
def pdp(Xq, **kw):
    return partial_dependence(mo, Xq, [0], kind="average", method="brute",
                              response_method="predict_proba", **kw)["average"][0]

rieng = partial_dependence(mo, Xte, [0], kind="individual", method="brute",
                           response_method="predict_proba", grid_resolution=9)
ic = rieng["individual"][0]
print("ICE tren %d khach, do trai trung binh %.4f"
      % (ic.shape[0], (ic.max(axis=0) - ic.min(axis=0)).mean()))
print("bien thien rieng cua tung khach (dau -> cuoi), trung binh |delta| = %.4f"
      % np.mean(np.abs(ic[:, -1] - ic[:, 0])))
print("so khach co delta > 0: %d | < 0: %d"
      % (int((ic[:, -1] - ic[:, 0] > 0).sum()), int((ic[:, -1] - ic[:, 0] < 0).sum())))

print("\nsai khac khi tang grid_resolution:")
for gr in (5, 9, 25, 60):
    p = pdp(Xte, grid_resolution=gr)
    print("  grid %2d: PDP trung binh %.4f | khoang %.4f | tong bien thien %.4f"
          % (gr, p.mean(), p.max() - p.min(), np.abs(np.diff(p)).sum()))

import timeit
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import partial_dependence
from sklearn.model_selection import train_test_split

def du_lieu(n=1500, seed=79):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-2, 2, n)
    x1 = rng.normal(size=(n, 2))
    x2 = rng.normal(size=n)
    z = 1.8 * x0 * np.sign(x2) + 0.8 * x1[:, 0] + rng.normal(0, 1.0, n)
    return np.column_stack([x0, x1, x2]), (rng.random(n) < 1/(1+np.exp(-z))).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
mo = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                    early_stopping=False, random_state=42).fit(Xtr, ytr)
def pdp(Xq, gr):
    return partial_dependence(mo, Xq, [0], kind="average", method="brute",
                              response_method="predict_proba",
                              grid_resolution=gr)["average"][0]

print("nhieu lay mau cua PDP (cung mo hinh, doi tap khach de lay trung binh):")
rng = np.random.default_rng(5)
for m in (30, 100, 450):
    ps = np.array([pdp(Xte[rng.choice(len(Xte), m, replace=False)], 9) for _ in range(8)])
    print("  %3d khach: trung binh %.4f | do lech giua 8 lan %.4f | do trai tai diem giua %.4f"
          % (m, ps.mean(), ps.std(axis=0).mean(), ps[:, 4].max() - ps[:, 4].min()))
print("  (450 = toan bo tap test: khong con nhieu lay mau, do trai 0,0000)")

print("\nchi phi (brute = grid x so khach lan du doan):")
for gr, m in [(9, 450), (60, 450), (9, 1500), (60, 1500)]:
    Xq = Xte[:m] if m <= len(Xte) else X
    def chay():
        pdp(Xq, gr)
    t = min(timeit.repeat(chay, number=1, repeat=3))
    print("  grid %2d, %4d khach = %6d lan du doan | %.3f giay"
          % (gr, m, gr * m, t))

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import partial_dependence
from sklearn.model_selection import train_test_split

def du_lieu(n=1500, seed=79):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-2, 2, n)
    x1 = rng.normal(size=(n, 2))
    x2 = rng.normal(size=n)
    z = 1.8 * x0 * np.sign(x2) + 0.8 * x1[:, 0] + rng.normal(0, 1.0, n)
    return np.column_stack([x0, x1, x2]), (rng.random(n) < 1/(1+np.exp(-z))).astype(int)

def pdp_tay(mo, Xq, cot, luoi):
    """Brute PDP tu dung: chep Xq, thay cot bang tung gia tri luoi, du doan, lay trung binh."""
    Xm = Xq.copy()
    ket = []
    for z in luoi:
        Xm[:, cot] = z
        ket.append(mo.predict_proba(Xm)[:, 1].mean())
    return np.array(ket)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
mo = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                    early_stopping=False, random_state=42).fit(Xtr, ytr)
rong = np.array([-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0])
trong = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("x0 trong du lieu: min %.2f max %.2f | ti le hang ngoai [-2,2]: %.1f %%"
      % (X[:, 0].min(), X[:, 0].max(), 100 * ((X[:, 0] < -2) | (X[:, 0] > 2)).mean()))
print("luoi RONG  (ra ngoai mien du lieu):", np.round(pdp_tay(mo, Xte, 0, rong), 4).tolist())
print("luoi TRONG (trong mien du lieu)  :", np.round(pdp_tay(mo, Xte, 0, trong), 4).tolist())
p = pdp_tay(mo, Xte, 0, rong)
print("  tu -6 den -2 doi %+.4f | tu +2 den +6 doi %+.4f | trong [-2,2] doi %+.4f"
      % (p[2] - p[0], p[6] - p[4], p[4] - p[2]))
r = partial_dependence(mo, Xte, [0], kind="average", method="brute",
                       response_method="predict_proba", grid_resolution=5)
print("\nluoi sklearn chon (grid_resolution=5):",
      np.round(r["grid_values"][0], 4).tolist())
print("phan vi 5%% / 95%% cua x0            :",
      np.round(np.percentile(Xte[:, 0], [5, 95]), 4).tolist())
print("min / max cua x0                    :",
      [round(Xte[:, 0].min(), 4), round(Xte[:, 0].max(), 4)])
a = pdp_tay(mo, Xtr, 0, trong)
b = pdp_tay(mo, Xte, 0, trong)
print("\nPDP tren train:", np.round(a, 4).tolist())
print("PDP tren test :", np.round(b, 4).tolist())
print("  lech tuyet doi lon nhat: %.4f | lech trung binh %.4f"
      % (np.max(np.abs(a - b)), np.mean(np.abs(a - b))))
