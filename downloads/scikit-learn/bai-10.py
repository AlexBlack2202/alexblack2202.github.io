# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-standardscaler-robustscaler-va-don-vi.md
COT = [10.0, 20.0, 30.0, 1000.0]

def trung_vi(a):
    n = len(a)
    giua = n // 2
    if n % 2 == 1:
        return a[giua]
    return (a[giua - 1] + a[giua]) / 2

def phan_vi(a, q):
    """Phân vị theo nội suy tuyến tính, đúng mặc định 'linear' của NumPy."""
    vt = q * (len(a) - 1)
    i = int(vt)
    phan_le = vt - i
    if i + 1 >= len(a):
        return a[-1]
    return a[i] + phan_le * (a[i + 1] - a[i])

n = len(COT)
tb = sum(COT) / n
ps = sum((x - tb) ** 2 for x in COT) / n
do_lech = ps ** 0.5
z = [(x - tb) / do_lech for x in COT]
sap = sorted(COT)
md = trung_vi(sap)
q1 = phan_vi(sap, 0.25)
q3 = phan_vi(sap, 0.75)
iqr = q3 - q1
r = [(x - md) / iqr for x in sap]
print("cot", COT)
print("trung binh", round(tb, 4), "phuong sai", round(ps, 4), "do lech chuan", round(do_lech, 4))
print("z", [round(v, 4) for v in z])
print("phan vi q1", q1, "trung vi", md, "q3", q3, "IQR", iqr)
print("robust", [round(v, 4) for v in r])
gop = sum((x - tb) ** 2 for x in COT if x != 1000.0)
tong = ps * n
print("phan phuong sai cua rieng 1000:", round((1000.0 - tb) ** 2 / tong, 4))
print("phan phuong sai cua ba diem con lai:", round(gop / tong, 4))
print("ba diem con lai chiem", round(gop / tong * 100, 2), "% phuong sai")

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

COT = [10.0, 20.0, 30.0, 1000.0]
X = np.array(COT).reshape(-1, 1)
for ten, sc in [("StandardScaler", StandardScaler()),
                ("RobustScaler", RobustScaler()),
                ("MinMaxScaler", MinMaxScaler())]:
    Z = sc.fit_transform(X)
    print(ten, [round(float(v), 4) for v in Z.ravel()])
std = StandardScaler().fit(X)
print("StandardScaler mean_", std.mean_, "var_", std.var_, "scale_", std.scale_)
ph = StandardScaler().fit(np.array([[10.0], [20.0], [30.0], [40.0]]))
print("mau 10..40: mean_", ph.mean_, "scale_ (ddof=0)",
      ph.scale_, "np.std ddof=1", np.std([10.0, 20.0, 30.0, 40.0], ddof=1))
rob = RobustScaler().fit(X)
print("RobustScaler center_", rob.center_, "scale_", rob.scale_)
mm = MinMaxScaler(feature_range=(0, 1)).fit(X)
print("MinMaxScaler data_min_", mm.data_min_, "data_max_", mm.data_max_, "scale_", mm.scale_)
thua = sp.csr_matrix(np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]))
ra = StandardScaler(with_mean=False).fit_transform(thua)
print("thua with_mean=False -> kieu", type(ra).__name__, "so phan tu khac 0", ra.nnz)
try:
    StandardScaler(with_mean=True).fit(thua)
except Exception as e:
    print("thua with_mean=True ->", type(e).__name__, str(e)[:80])

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(4)
n = 60
so_don = rng.integers(1, 21, n).astype(float)
doanh_so = rng.uniform(5000.0, 60000.0, n)
y = (doanh_so > 30000.0).astype(int)
doanh_so[7] = 4_000_000.0
y[7] = 1
X = np.column_stack([so_don, doanh_so])
cv = StratifiedKFold(5, shuffle=True, random_state=0)

dung = cross_val_score(
    make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    X, y, cv=cv, scoring="accuracy")
X_nhiem = StandardScaler().fit_transform(X)
sai = cross_val_score(KNeighborsClassifier(n_neighbors=5), X_nhiem, y, cv=cv,
                      scoring="accuracy")
print("dung: scaler hoc trong tung fold ", [round(float(v), 4) for v in dung],
      "trung binh", round(float(dung.mean()), 4))
print("sai : scaler hoc ca tap du lieu ", [round(float(v), 4) for v in sai],
      "trung binh", round(float(sai.mean()), 4))
tat_ca = StandardScaler().fit(X)
train_dau, _ = next(iter(cv.split(X, y)))
mot_fold = StandardScaler().fit(X[train_dau])
print("mean_ hoc ca tap", [round(float(v), 2) for v in tat_ca.mean_],
      "scale_", [round(float(v), 2) for v in tat_ca.scale_])
print("mean_ hoc tren fold dau", [round(float(v), 2) for v in mot_fold.mean_],
      "scale_", [round(float(v), 2) for v in mot_fold.scale_])
print("so dong hoc ca tap", X.shape[0],
      "so dong hoc tren fold dau", int(train_dau.size))

import timeit

import numpy as np
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(2)
big = rng.normal(200.0, 40.0, size=(200_000, 8))
sc = StandardScaler()
so_lan = 5
t_fit = min(timeit.repeat(lambda: sc.fit(big), number=1, repeat=so_lan))
sc.fit(big)
mean, scale = sc.mean_, sc.scale_

def thu_vien():
    sc.transform(big)

def numpy_thuan():
    (big - mean) / scale

t1 = min(timeit.repeat(thu_vien, number=1, repeat=so_lan))
t2 = min(timeit.repeat(numpy_thuan, number=1, repeat=so_lan))
print("kich thuoc", big.shape, "MB", round(big.nbytes / 1e6, 1))
print("fit StandardScaler ", round(t_fit * 1e3, 2), "ms")
print("transform thu vien", round(t1 * 1e3, 2), "ms")
print("(x - mean) / scale", round(t2 * 1e3, 2), "ms")
print("thu vien cham hon  ", round(t1 / t2, 2), "lan")

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

def du_lieu(n=1200, seed=5):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 21, n).astype(float)
    doanh_so = rng.uniform(5000.0, 250000.0, n)
    nhieu = rng.random(n) < 0.05
    y = ((so_don > 10.0) ^ (doanh_so > 100000.0)).astype(int)
    y[nhieu] = 1 - y[nhieu]
    return so_don, doanh_so, y

so_don, doanh_so, y = du_lieu()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

def diem(X, scaler):
    knn = KNeighborsClassifier(n_neighbors=15)
    pipe = knn if scaler is None else make_pipeline(scaler, knn)
    return cross_val_score(pipe, X, y, cv=cv, scoring="accuracy").mean()

X = np.column_stack([so_don, doanh_so])
d1 = (X[0, 0] - X[1, 0]) ** 2
d2 = (X[0, 1] - X[1, 1]) ** 2
print("khach 0", [round(float(v), 1) for v in X[0]],
      "khach 1", [round(float(v), 1) for v in X[1]])
print("phan khoang cach binh phuong tu doanh so:", round(d2 / (d1 + d2), 4))
print("phuong sai so don", round(float(so_don.var()), 2),
      "phuong sai doanh so", round(float(doanh_so.var()), 2))
for ten, Xd in [("nghin dong", X), ("doi sang trieu dong", np.column_stack([so_don, doanh_so / 1000.0]))]:
    print(ten, "raw", round(diem(Xd, None), 4),
          "| Standard", round(diem(Xd, StandardScaler()), 4),
          "| Robust", round(diem(Xd, RobustScaler()), 4),
          "| MinMax", round(diem(Xd, MinMaxScaler()), 4))
print("-- 3% dong ghi sai don vi (nhan 1000 vao cot doanh so)")
rng = np.random.default_rng(9)
X_bay = X.copy()
hong = rng.random(len(y)) < 0.03
X_bay[hong, 1] = X_bay[hong, 1] * 1000.0
print("so dong hong", int(hong.sum()), "trung binh cot", round(float(X_bay[:, 1].mean()), 2),
      "so voi", round(float(X[:, 1].mean()), 2))
for ten, Xd in [("sach", X), ("co dong hong", X_bay)]:
    print(ten, "raw", round(diem(Xd, None), 4),
          "| Standard", round(diem(Xd, StandardScaler()), 4),
          "| Robust", round(diem(Xd, RobustScaler()), 4),
          "| MinMax", round(diem(Xd, MinMaxScaler()), 4))

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu_hoi_quy(n=800, seed=11):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 21, n).astype(float)
    chi_tieu = rng.uniform(5000.0, 250000.0, n)
    muc_tieu = 40.0 * so_don + 0.55 * chi_tieu + rng.normal(0.0, 2000.0, n)
    return so_don, chi_tieu, muc_tieu

so_don, chi_tieu, muc_tieu = du_lieu_hoi_quy()
for ten, tien in [("nghin dong", chi_tieu), ("dong", chi_tieu * 1000.0)]:
    X = np.column_stack([so_don, tien])
    tho = LinearRegression().fit(X, muc_tieu)
    chuan = make_pipeline(StandardScaler(), LinearRegression()).fit(X, muc_tieu)
    he_so_chuan = chuan[-1].coef_
    print(ten,
          "he so tho", [round(float(v), 6) for v in tho.coef_],
          "intercept", round(float(tho.intercept_), 2))
    print(ten,
          "he so sau StandardScaler", [round(float(v), 4) for v in he_so_chuan],
          "R2", round(float(chuan.score(X, muc_tieu)), 4))
ti_le = 1000.0
print("he so cot tien tho bi chia", ti_le, "lan khi doi nghin dong -> dong")
