# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-hoi-quy-tuyen-tinh-va-phan-du.md
def hoi_quy_ba_diem(xs, ys):
    """Nghiệm bình phương tối thiểu cho một biến: w = Sxy/Sxx, b = ybar - w*xbar."""
    n = len(xs)
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    sxy = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
    sxx = sum((x - xbar) ** 2 for x in xs)
    w = sxy / sxx
    b = ybar - w * xbar
    return b, w

xs = [20.0, 25.0, 30.0]
ys = [30.0, 44.0, 50.0]
b, w = hoi_quy_ba_diem(xs, ys)
du_bao = [b + w * x for x in xs]
phan_du = [y - yhat for y, yhat in zip(ys, du_bao)]
print("do doc", w, "| chan", round(b, 4))
print("du bao", [round(v, 4) for v in du_bao])
print("phan du", [round(v, 4) for v in phan_du])
print("tong phan du", round(sum(phan_du), 10))
sse = sum(r * r for r in phan_du)
ybar = sum(ys) / len(ys)
sst = sum((y - ybar) ** 2 for y in ys)
print("SSE", round(sse, 4), "SST", round(sst, 4), "R2", round(1 - sse / sst, 4))

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

def du_lieu(n=800, seed=11):
    """Chi tieu thang nay, so don, ngay tu lan cuoi, so lan ghe; nhan la chi tieu thang sau."""
    rng = np.random.default_rng(seed)
    so_don = rng.poisson(4.0, n).astype(float)
    chi_tieu = so_don * 180.0 + rng.normal(0.0, 120.0, n)
    ngay = rng.integers(1, 120, n).astype(float)
    so_lan = rng.integers(1, 9, n).astype(float)
    y = (0.55 * chi_tieu + 12.0 * so_don - 1.7 * ngay + 8.0 * so_lan
         + rng.normal(0.0, 60.0, n))
    X = np.column_stack([chi_tieu, so_don, ngay, so_lan])
    return X, y

X, y = du_lieu()
cat = int(len(y) * 0.75)
Xtr, Xte, ytr, yte = X[:cat], X[cat:], y[:cat], y[cat:]
mo = LinearRegression().fit(Xtr, ytr)
ten = ["chi_tieu", "so_don", "ngay", "so_lan"]
print("he so", dict(zip(ten, np.round(mo.coef_, 4).tolist())))
print("chan", round(float(mo.intercept_), 3))
ph = ytr - mo.predict(Xtr)
print("tong phan du", format(float(ph.sum()), ".10f"), "| trung binh", format(float(ph.mean()), ".13f"))
print("MAE train", round(float(mean_absolute_error(ytr, mo.predict(Xtr))), 3),
      "| MAE test", round(float(mean_absolute_error(yte, mo.predict(Xte))), 3))
print("R2 test", round(float(mo.score(Xte, yte)), 4))
Xc = Xtr - Xtr.mean(axis=0)
tich = Xc.T @ ph
print("goc giua cot va phan du", np.round(tich / (np.abs(Xc).max(axis=0) * np.abs(ph).sum()), 12).tolist())

import timeit
import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(2)
n, p = 60_000, 20
X = rng.normal(size=(n, p))
he_so = rng.normal(size=p)
y = X @ he_so + 2.0 + rng.normal(scale=1.5, size=n)
print("dang X", X.shape, "MB", round(X.nbytes / 1e6, 1))

mo = LinearRegression().fit(X, y)

def nghiem_thu_cong(X, y):
    """Them cot 1 vao dau roi giai binh phuong toi thieu bang lstsq."""
    A = np.column_stack([np.ones(len(y)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0]

t_sk = min(timeit.repeat(lambda: LinearRegression().fit(X, y), number=1, repeat=2))
t_np = min(timeit.repeat(lambda: nghiem_thu_cong(X, y), number=1, repeat=2))
theta = nghiem_thu_cong(X, y)
c = np.concatenate([[mo.intercept_], mo.coef_])
print("sklearn %.1f ms | lstsq %.1f ms | chenh he so lon nhat %.2e"
      % (t_sk * 1e3, t_np * 1e3, float(np.abs(c - theta).max())))
print("chan sklearn", round(float(mo.intercept_), 4), "| chan lstsq", round(float(theta[0]), 4))

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(5)
n = 1200
chi_tieu = rng.gamma(shape=2.0, scale=350.0, size=n)      # lech phai, nhu chi tieu that
so_don = chi_tieu / 180.0 + rng.normal(0.0, 1.5, n)
nhieu = rng.normal(0.0, 1.0, n) * (20.0 + 0.25 * chi_tieu)   # sai so tang theo chi tieu
y = (0.6 * chi_tieu + 0.00035 * chi_tieu ** 2 + 5.0 * so_don + nhieu)
X = np.column_stack([chi_tieu, so_don])

mo = LinearRegression().fit(X, y)
ph = y - mo.predict(X)
print("MAE tuyen tinh", round(float(mean_absolute_error(y, mo.predict(X))), 2))

chieu = np.argsort(mo.predict(X))
nhom = np.array_split(chieu, 5)
print("nhom theo du bao: trung binh phan du | do lech chuan phan du")
for i, g in enumerate(nhom, 1):
    print("  nhom %d  %8.2f | %7.2f" % (i, ph[g].mean(), ph[g].std()))

X2 = np.column_stack([chi_tieu, so_don, chi_tieu ** 2])
mo2 = LinearRegression().fit(X2, y)
print("MAE co so hang bac hai", round(float(mean_absolute_error(y, mo2.predict(X2))), 2))
print("he so bac hai", round(float(mo2.coef_[2]), 7), "| he so that 0.00035")

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(11)
n = 800
so_don = rng.poisson(4.0, n).astype(float)
chi_tieu = so_don * 180.0 + rng.normal(0.0, 120.0, n)
ngay = rng.integers(1, 120, n).astype(float)
y = 0.55 * chi_tieu + 12.0 * so_don - 1.7 * ngay + rng.normal(0.0, 60.0, n)
cat = 600
nhan = ["chi_tieu", "so_don", "ngay"]
X = np.column_stack([chi_tieu, so_don, ngay])
mo = LinearRegression().fit(X[:cat], y[:cat])
du_bao_cu = mo.predict(X[cat:])
print("truoc:", dict(zip(nhan, np.round(mo.coef_, 4).tolist())),
      "| MAE test", round(float(mean_absolute_error(y[cat:], du_bao_cu)), 3))

X2 = np.column_stack([chi_tieu, so_don, ngay, chi_tieu / 2.0])
mo2 = LinearRegression().fit(X2[:cat], y[:cat])
d2 = mo2.predict(X2[cat:])
print("sau (cot trung dung nua):", dict(zip(nhan + ["chi_tieu_nua"], np.round(mo2.coef_, 4).tolist())),
      "| MAE test", round(float(mean_absolute_error(y[cat:], d2)), 3))
print("chenh du bao lon nhat", round(float(np.abs(d2 - du_bao_cu).max()), 9))
print("tong hieu ung cot chi tieu", round(float(mo2.coef_[0] + 0.5 * mo2.coef_[3]), 4))
print("hang cua X (xep hang)", np.linalg.matrix_rank(X2[:cat]), "tren", X2.shape[1], "cot")
