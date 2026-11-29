# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-dien-gia-tri-thieu-va-missing-indicator.md
COT = [10.0, None, 20.0, 40.0, 100.0]

def trung_vi(gia_tri):
    da_sap = sorted(gia_tri)
    n = len(da_sap)
    giua = n // 2
    if n % 2 == 1:
        return da_sap[giua]
    return (da_sap[giua - 1] + da_sap[giua]) / 2

def do_lech_chuan(gia_tri):
    m = sum(gia_tri) / len(gia_tri)
    return (sum((x - m) ** 2 for x in gia_tri) / len(gia_tri)) ** 0.5

da_thay = [x for x in COT if x is not None]
m = trung_vi(da_thay)
dien = [m if x is None else x for x in COT]
co = [1 if x is None else 0 for x in COT]
tb = sum(da_thay) / len(da_thay)
print("so quan sat", len(COT), "so thay duoc", len(da_thay))
print("trung vi", m)
print("trung binh", round(tb, 4))
print("sau dien", dien)
print("co thieu", co)
print("do lech chuan truoc", round(do_lech_chuan(da_thay), 4))
print("do lech chuan sau ", round(do_lech_chuan(dien), 4))

import warnings

import numpy as np
from sklearn.impute import MissingIndicator, SimpleImputer

warnings.simplefilter("ignore")

X = np.array([[10.0], [np.nan], [20.0], [40.0], [100.0]])
imp = SimpleImputer(strategy="median", add_indicator=True)
Z = imp.fit_transform(X)
print("statistics_", imp.statistics_)
print("indicator_.features_", imp.indicator_.features_)
print("dang ma tran", Z.shape)
print(Z)
for ten, s in [("mean", "mean"), ("median", "median"), ("zero", 0.0)]:
    if s == 0.0:
        kq = SimpleImputer(strategy="constant", fill_value=0.0).fit_transform(X)
    else:
        kq = SimpleImputer(strategy=s).fit_transform(X)
    print(ten, kq.ravel(), "trung binh cot", round(float(kq.mean()), 4))
trong = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]])
for giu in (False, True):
    kq = SimpleImputer(strategy="median", keep_empty_features=giu).fit_transform(trong)
    print("keep_empty_features", giu, "->", kq.shape, kq[:, -1] if giu else "cot bi bo")
imp2 = SimpleImputer(strategy="median", add_indicator=True).fit([[1.0], [2.0], [3.0]])
ra = imp2.transform([[1.0], [np.nan]])
print("fit sach, transform co NaN -> ", ra.shape, "cot co", list(imp2.indicator_.features_))
all_ind = MissingIndicator(features="all").fit_transform([[1.0, np.nan], [np.nan, 2.0]])
print("MissingIndicator features=all", all_ind.shape)

import timeit

import numpy as np
from sklearn.impute import SimpleImputer

rng = np.random.default_rng(3)
big = rng.normal(size=(200_000, 8))
thieu = rng.random(big.shape) < 0.10
big[thieu] = np.nan
imp = SimpleImputer(strategy="median")
so_lan = 3
t_fit = min(timeit.repeat(lambda: imp.fit(big), number=1, repeat=so_lan))
imp.fit(big)
med = np.nanmedian(big, axis=0)

def thu_vien():
    imp.transform(big)

def numpy_thuan():
    np.where(np.isnan(big), med, big)

t1 = min(timeit.repeat(thu_vien, number=1, repeat=so_lan))
t2 = min(timeit.repeat(numpy_thuan, number=1, repeat=so_lan))
t3 = min(timeit.repeat(lambda: np.nanmedian(big, axis=0), number=1, repeat=so_lan))
print("kich thuoc", big.shape, "MB", round(big.nbytes / 1e6, 1),
      "ty le thieu", round(float(thieu.mean()), 4))
print("fit SimpleImputer      ", round(t_fit * 1e3, 1), "ms")
print("transform thu vien     ", round(t1 * 1e3, 1), "ms")
print("np.where, med co san   ", round(t2 * 1e3, 1), "ms")
print("tinh lai np.nanmedian  ", round(t3 * 1e3, 1), "ms")
print("thu vien cham hon      ", round(t1 / t2, 2), "lan")

import warnings

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")

def du_lieu_cua_hang(n=1500, seed=7):
    rng = np.random.default_rng(seed)
    so_don = rng.poisson(4.0, n).astype(float)
    chi_tieu = np.clip(so_don * rng.normal(180.0, 60.0, n), 20.0, None)
    ngay = rng.integers(1, 120, n).astype(float)
    logit = -1.4 + 0.32 * so_don - 0.02 * ngay + 0.0022 * chi_tieu
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return np.column_stack([so_don, chi_tieu, ngay]), y

X, y = du_lieu_cua_hang()
rng = np.random.default_rng(11)
n = X.shape[0]

X_mcar = X.copy()
mcar = rng.random(n) < 0.15
X_mcar[mcar, 1] = np.nan

X_mnar = X.copy()
nguong = np.quantile(X[:, 1], 0.75)
p_miss = np.where(X[:, 1] > nguong, 0.85, 0.03)
mnar = rng.random(n) < p_miss
X_mnar[mnar, 1] = np.nan

print("ty le thieu MCAR", round(float(mcar.mean()), 4), "MNAR", round(float(mnar.mean()), 4))
print("chi tieu TB goc nhom bi xoa", round(float(X[mnar, 1].mean()), 1),
      "nhom con lai", round(float(X[~mnar, 1].mean()), 1))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

def diem(Xd, co):
    imp = SimpleImputer(strategy="median", add_indicator=co)
    pipe = make_pipeline(imp, StandardScaler(), LogisticRegression(max_iter=2000))
    return cross_val_score(pipe, Xd, y, cv=cv, scoring="roc_auc")

for ten, Xd in [("MCAR", X_mcar), ("MNAR", X_mnar)]:
    a = diem(Xd, False)
    b = diem(Xd, True)
    print(ten, "chi dien", round(a.mean(), 4), "+-", round(a.std(), 4),
          "| dien + co", round(b.mean(), 4), "+-", round(b.std(), 4))
    if ten == "MNAR":
        print("MNAR tung fold", [round(float(v), 4) for v in (b - a)])
        print("MNAR so fold co loi", int((b > a).sum()), "tren", len(a))
