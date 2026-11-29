# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-gradient-boosting-va-hoc-phan-du.md
y = [10.0, 20.0, 30.0]
goc = 20.0

def mse(du_doan):
    return sum((a - b) ** 2 for a, b in zip(y, du_doan)) / len(y)

print("du doan ban dau:", [goc] * 3,
      "| MSE %.4f (= %.1f/3)" % (mse([goc] * 3), mse([goc] * 3) * 3))
phan_du = [a - goc for a in y]
print("phan du:", phan_du)

for eta in (1.0, 0.5, 0.1):
    moi = [goc + eta * r for r in phan_du]
    print("eta %.1f -> %s | MSE %.4f (= %.1f/3)"
          % (eta, moi, mse(moi), round(mse(moi) * 3, 2)))

print("nhieu buoc voi eta = 0.5, coi nhu cay hoc dung phan du moi buoc:")
du_doan = [goc] * 3
for buoc in range(1, 5):
    du_doan = [d + 0.5 * (t - d) for d, t in zip(du_doan, y)]
    print("  buoc %d: %s | MSE %.4f | phan du lon nhat %.4f"
          % (buoc, [round(d, 3) for d in du_doan], mse(du_doan),
             max(abs(t - d) for d, t in zip(du_doan, y))))

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

def du_lieu(n=1500, seed=31):
    """Chi tieu thang sau: co nguong, co tuong tac, cong nhieu."""
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)          # đơn vị nghìn đồng
    y = (120 * so_don + 0.8 * chi_tieu + 900 * (ngay < 20)
         + 60 * np.maximum(so_don - 6, 0) * 3 + rng.normal(0.0, 150.0, n))
    return np.column_stack([so_don, ngay, chi_tieu]), y

X, y = du_lieu()
print("so hang %d | y trung binh %.1f | do lech chuan %.1f"
      % (len(y), y.mean(), y.std()))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
print("%-8s %-8s %10s %10s" % ("rate", "so vong", "MAE train", "MAE test"))
for rate, so_vong in ((0.3, 100), (0.1, 100), (0.03, 100), (0.03, 400)):
    mo = HistGradientBoostingRegressor(learning_rate=rate, max_iter=so_vong,
                                       max_leaf_nodes=15, min_samples_leaf=20,
                                       early_stopping=False, random_state=42).fit(Xtr, ytr)
    print("%-8g %-8d %10.1f %10.1f"
          % (rate, so_vong, mean_absolute_error(ytr, mo.predict(Xtr)),
             mean_absolute_error(yte, mo.predict(Xte))))

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

def du_lieu(n=1500, seed=31):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    y = (120 * so_don + 0.8 * chi_tieu + 900 * (ngay < 20)
         + 60 * np.maximum(so_don - 6, 0) * 3 + rng.normal(0.0, 150.0, n))
    return np.column_stack([so_don, ngay, chi_tieu]), y

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
mo = HistGradientBoostingRegressor(random_state=42).fit(Xtr, ytr)
print("co staged_predict:", hasattr(mo, "staged_predict"),
      "| n_iter_ (Hist, early_stopping=True mac dinh):", mo.n_iter_)

print("%-22s %6s %10s %10s" % ("cau hinh", "n_iter_", "MAE train", "MAE test"))
for ten, mo in [
    ("mac dinh (early stop)", HistGradientBoostingRegressor(random_state=42)),
    ("khong early stop, 500", HistGradientBoostingRegressor(
        max_iter=500, early_stopping=False, random_state=42)),
    ("max_leaf_nodes=31", HistGradientBoostingRegressor(
        max_leaf_nodes=31, early_stopping=False, max_iter=300, random_state=42)),
    ("max_leaf_nodes=7", HistGradientBoostingRegressor(
        max_leaf_nodes=7, early_stopping=False, max_iter=300, random_state=42)),
    ("max_leaf_nodes=7, l2=10", HistGradientBoostingRegressor(
        max_leaf_nodes=7, l2_regularization=10.0, early_stopping=False,
        max_iter=300, random_state=42)),
]:
    mo.fit(Xtr, ytr)
    print("%-22s %6d %10.1f %10.1f"
          % (ten, mo.n_iter_, mean_absolute_error(ytr, mo.predict(Xtr)),
             mean_absolute_error(yte, mo.predict(Xte))))

gbr = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=3,
                                random_state=42).fit(Xtr, ytr)
duong_tr = list(gbr.staged_predict(Xtr))
duong_te = list(gbr.staged_predict(Xte))
print("%-8s %10s %10s" % ("vong", "MAE train", "MAE test"))
for i in range(39, len(duong_tr), 40):
    print("%-8d %10.1f %10.1f"
          % (i + 1, mean_absolute_error(ytr, duong_tr[i]),
             mean_absolute_error(yte, duong_te[i])))

import timeit
import numpy as np
from sklearn.ensemble import (GradientBoostingRegressor,
                              HistGradientBoostingRegressor,
                              RandomForestRegressor)

rng = np.random.default_rng(3)
n = 8000
X = rng.normal(size=(n, 10))
y = (2 * X[:, 0] + np.sin(3 * X[:, 1]) + 0.5 * X[:, 2] * X[:, 3]
     + rng.normal(0, 0.3, n))
Xq = rng.normal(size=(2000, 10))
print("%-32s %10s %11s" % ("mo hinh", "fit (ms)", "predict (ms)"))
for ten, tao in [
    ("HistGradientBoosting (500 vong)", lambda: HistGradientBoostingRegressor(
        max_iter=500, early_stopping=False, random_state=42)),
    ("GradientBoosting (500 vong, sau 3)", lambda: GradientBoostingRegressor(
        n_estimators=500, max_depth=3, random_state=42)),
    ("RandomForest (100 cay)", lambda: RandomForestRegressor(
        n_estimators=100, n_jobs=1, random_state=42)),
]:
    t1 = min(timeit.repeat(lambda: tao().fit(X, y), number=1, repeat=2))
    mo = tao().fit(X, y)
    t2 = min(timeit.repeat(lambda: mo.predict(Xq), number=1, repeat=2))
    print("%-32s %9.0fms %10.0fms" % (ten, t1 * 1e3, t2 * 1e3))

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=1500, seed=31):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    y = (120 * so_don + 0.8 * chi_tieu + 900 * (ngay < 20)
         + 60 * np.maximum(so_don - 6, 0) * 3 + rng.normal(0.0, 150.0, n))
    return np.column_stack([so_don, ngay, chi_tieu]), y

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
print("huan luyen %d | test %d | MAE cua doan trung binh: %.1f"
      % (len(ytr), len(yte),
         mean_absolute_error(yte, DummyRegressor(strategy="mean").fit(Xtr, ytr).predict(Xte))))
print("%-34s %10s %10s" % ("mo hinh", "MAE train", "MAE test"))
for ten, mo in [
    ("Ridge co chuan hoa", make_pipeline(StandardScaler(), Ridge())),
    ("RandomForest 300 cay", RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                                   n_jobs=1, random_state=42)),
    ("HistGB early stopping", HistGradientBoostingRegressor(random_state=42)),
    ("HistGB la 7, 300 vong", HistGradientBoostingRegressor(
        max_leaf_nodes=7, max_iter=300, early_stopping=False, random_state=42)),
]:
    mo.fit(Xtr, ytr)
    print("%-34s %10.1f %10.1f"
          % (ten, mean_absolute_error(ytr, mo.predict(Xtr)),
             mean_absolute_error(yte, mo.predict(Xte))))

luoi = GridSearchCV(HistGradientBoostingRegressor(random_state=42),
                    {"learning_rate": [0.05, 0.1, 0.3], "max_leaf_nodes": [7, 15, 63]},
                    cv=4, scoring="neg_mean_absolute_error", n_jobs=-1)
luoi.fit(Xtr, ytr)
print("tot nhat:", luoi.best_params_, "| CV MAE %.1f" % -luoi.best_score_,
      "| n_iter_ %d" % luoi.best_estimator_.n_iter_)
print("MAE test %.1f" % mean_absolute_error(yte, luoi.predict(Xte)))
