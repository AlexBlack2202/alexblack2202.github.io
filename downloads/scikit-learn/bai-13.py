# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-bien-doi-dac-trung-va-bien-muc-tieu.md
import numpy as np

print("ln(100)   =", round(float(np.log(100)), 4))
print("ln(1.000) =", round(float(np.log(1000)), 4))
print("chênh lệch =", round(float(np.log(1000) - np.log(100)), 4))
print("trung bình cộng =", round((100.0 + 1000.0) / 2, 2))
print("trung bình nhân =", round(float(np.sqrt(100.0 * 1000.0)), 2))

buoc_lon = float(np.log1p(1010) - np.log1p(1000))
buoc_nho = float(np.log1p(20) - np.log1p(10))
print("1.000 lên 1.010 trên log1p:", round(buoc_lon, 5))
print("10 lên 20 trên log1p      :", round(buoc_nho, 5))
print("gấp số lần:", round(buoc_nho / buoc_lon, 1))

import numpy as np

a = np.array([2.0, 1.0, 4.0])
b = np.array([5.0, 3.0, 0.0])
Z = np.column_stack([a, b, a * a, a * b, b * b])
print("cột:", ["a", "b", "a²", "a·b", "b²"])
print("shape:", Z.shape)
print("hàng 0:", Z[0].tolist())

y = np.array([0.0, 3.0, 15.0])
z = np.log1p(y)
print("log1p(y):", np.round(z, 4).tolist())
print("expm1(z):", np.round(np.expm1(z), 4).tolist())
print("log1p(0):", np.log1p(0.0))

import numpy as np

from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(13)
n = 300
so_don = rng.poisson(3.0, n).astype(float)
ngay = rng.integers(0, 31, n).astype(float)
luot = rng.poisson(6.0, n).astype(float)
muc = 40.0 + 18.0 * so_don - 1.5 * ngay + 9.0 * luot + rng.gamma(2.0, 45.0, n)
y = np.round(np.clip(muc, 0.0, None), 1)
X = np.column_stack([so_don, ngay, luot])
cat = int(n * 0.7)
Xtr, Xte, ytr, yte = X[:cat], X[cat:], y[:cat], y[cat:]


def pipeline():
    return make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        Ridge(alpha=10.0),
    )


raw = pipeline().fit(Xtr, ytr)
log_model = TransformedTargetRegressor(
    regressor=pipeline(), func=np.log1p, inverse_func=np.expm1
).fit(Xtr, ytr)

print("số đặc trưng:", log_model.regressor_[0].n_output_features_)
print("MAE thường (nghìn đồng):", round(mean_absolute_error(yte, raw.predict(Xte)), 4))
print("MAE log    (nghìn đồng):", round(mean_absolute_error(yte, log_model.predict(Xte)), 4))
print("ba dự báo đầu:", np.round(log_model.predict(Xte[:3]), 2).tolist())

import numpy as np

from sklearn.preprocessing import PolynomialFeatures

pf = PolynomialFeatures(degree=2, include_bias=False).fit(np.zeros((2, 3)))
print("powers_:")
print(pf.powers_)
print("tên cột:", list(pf.get_feature_names_out(["so_don", "ngay", "luot"])))
for d in (1, 2, 3, 4):
    p = PolynomialFeatures(degree=d, include_bias=False).fit(np.zeros((2, 3)))
    print("bậc", d, "số cột", p.n_output_features_)
p10 = PolynomialFeatures(degree=2, include_bias=False).fit(np.zeros((2, 10)))
print("10 đặc trưng, bậc 2:", p10.n_output_features_, "cột")

import numpy as np


def do_lech(v):
    m = v.mean()
    s = v.std()
    return float(((v - m) ** 3).mean() / s ** 3)


rng = np.random.default_rng(13)
n = 300
so_don = rng.poisson(3.0, n).astype(float)
ngay = rng.integers(0, 31, n).astype(float)
luot = rng.poisson(6.0, n).astype(float)
muc = 40.0 + 18.0 * so_don - 1.5 * ngay + 9.0 * luot + rng.gamma(2.0, 45.0, n)
y = np.round(np.clip(muc, 0.0, None), 1)

print("độ lệch của y      :", round(do_lech(y), 3))
print("độ lệch của log1p(y):", round(do_lech(np.log1p(y)), 3))
print("y nhỏ nhất:", float(y.min()), "y lớn nhất:", float(y.max()))
print("trung bình y:", round(float(y.mean()), 2), "trung vị y:", round(float(np.median(y)), 2))

import numpy as np

from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(13)
n = 300
so_don = rng.poisson(3.0, n).astype(float)
ngay = rng.integers(0, 31, n).astype(float)
luot = rng.poisson(6.0, n).astype(float)
muc = 40.0 + 18.0 * so_don - 1.5 * ngay + 9.0 * luot + rng.gamma(2.0, 45.0, n)
y = np.round(np.clip(muc, 0.0, None), 1)
X = np.column_stack([so_don, ngay, luot])
cat = int(n * 0.7)
Xtr, Xte, ytr, yte = X[:cat], X[cat:], y[:cat], y[cat:]


def pipeline():
    return make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        Ridge(alpha=10.0),
    )


raw = pipeline().fit(Xtr, ytr)
log_model = TransformedTargetRegressor(
    regressor=pipeline(), func=np.log1p, inverse_func=np.expm1
).fit(Xtr, ytr)
pred = log_model.predict(Xte)

print("trung bình dự báo      :", round(float(pred.mean()), 4))
print("expm1 của trung bình z :", round(float(np.expm1(np.log1p(yte).mean())), 4))
print("trung bình thực tế     :", round(float(yte.mean()), 4))
it = Xte[:, 2] <= 5
for nhan, m in [("ít lượt", it), ("nhiều lượt", ~it)]:
    print(nhan, "số khách", int(m.sum()),
          "MAE thường", round(mean_absolute_error(yte[m], raw.predict(Xte[m])), 2),
          "MAE log", round(mean_absolute_error(yte[m], pred[m]), 2))

import numpy as np

sai_so = np.array([20.0, 20.0, 20.0])
muc = np.array([100.0, 500.0, 1000.0])
print("sai số tuyệt đối:", sai_so.tolist())
print("sai số tương đối %:", np.round(sai_so / muc * 100, 1).tolist())
print("MAE trên ba khách:", round(float(sai_so.mean()), 2))
print("sai số tương đối bình quân %:", round(float((sai_so / muc * 100).mean()), 1))

import numpy as np

y = np.array([0.0, 3.0, 15.0])
z = np.log1p(y)
print("expm1 của trung bình log:", round(float(np.expm1(z.mean())), 4))
print("trung bình của tiền     :", round(float(y.mean()), 4))

with np.errstate(divide="ignore"):
    bad = np.log(y)
print("np.log khi có số 0:", bad.tolist())
print("np.log1p khi có số 0:", np.log1p(y).round(4).tolist())
