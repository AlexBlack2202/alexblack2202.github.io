# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-ridge-lasso-va-elastic-net.md
def ridge_mot_diem(x, y, alpha):
    """Nghiệm Ridge cho một điểm, không chặn: w = x*y / (x^2 + alpha)."""
    return (x * y) / (x * x + alpha)

def lasso_mot_diem(x, y, alpha):
    """Nghiệm Lasso một điểm với mục tiêu (1/2)(y - x w)^2 + alpha|w|."""
    c = x * y / (x * x)            # nghiệm bình phương tối thiểu
    nguong = alpha / (x * x)       # ngưỡng co do phạt L1
    return max(abs(c) - nguong, 0.0) * (1 if c >= 0 else -1)

x, y = 2.0, 6.0
print("nghiem binh phuong toi thieu", round(x * y / (x * x), 4))
for alpha in (0, 2, 8):
    print("ridge alpha=%-4s w=%s" % (alpha, round(ridge_mot_diem(x, y, alpha), 4)))
for alpha in (0.5, 2, 4, 6):
    print("lasso alpha=%-4s w=%s" % (alpha, round(lasso_mot_diem(x, y, alpha), 4)))

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge

x = np.array([[2.0]])
y = np.array([6.0])

print("Ridge, cung alpha")
for alpha in (0.0, 2.0, 8.0):
    m = Ridge(alpha=alpha, fit_intercept=False).fit(x, y)
    print("  alpha=%-4s coef=%s" % (alpha, round(float(m.coef_[0]), 4)))

print("Lasso, cung alpha")
for alpha in (0.5, 2.0, 6.0, 12.0):
    m = Lasso(alpha=alpha, fit_intercept=False, max_iter=100000).fit(x, y)
    print("  alpha=%-4s coef=%s" % (alpha, round(float(m.coef_[0]), 4)))

print("ElasticNet alpha=2, l1_ratio khac nhau")
for r in (0.0, 0.5, 1.0):
    m = ElasticNet(alpha=2.0, l1_ratio=r, fit_intercept=False, max_iter=100000).fit(x, y)
    print("  l1_ratio=%-4s coef=%s" % (r, round(float(m.coef_[0]), 4)))

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

rng = np.random.default_rng(0)
n = 200
x1 = rng.normal(size=n)
x2 = x1 + rng.normal(0.0, 0.02, n)      # gan nhu trung voi x1
x3 = rng.normal(size=n)                  # nhieu, khong lien quan nhan
X = np.column_stack([x1, x2, x3])
y = 2.0 * x1 + rng.normal(0.0, 0.2, n)

for ten, m in [("OLS", LinearRegression()),
               ("Ridge alpha=1", Ridge(alpha=1.0)),
               ("Lasso alpha=0.05", Lasso(alpha=0.05, max_iter=100000)),
               ("ElasticNet a=0.05 r=0.5", ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=100000))]:
    m.fit(X, y)
    coef = np.round(m.coef_, 4)
    print("%-24s coef=%s  so coef dung 0=%d" % (ten, coef.tolist(), int((m.coef_ == 0).sum())))

print("tong |coef| cua hai cot dau")
for ten, m in [("Ridge alpha=1", Ridge(alpha=1.0)), ("Lasso alpha=0.05", Lasso(alpha=0.05, max_iter=100000))]:
    m.fit(X, y)
    print("  %-20s %s" % (ten, round(float(abs(m.coef_[0]) + abs(m.coef_[1])), 4)))

import timeit
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, Ridge

warnings.simplefilter("ignore", ConvergenceWarning)

rng = np.random.default_rng(3)
n, p = 60_000, 40
X = rng.normal(size=(n, p))
he_so = np.zeros(p)
he_so[:8] = rng.normal(scale=1.5, size=8)
y = X @ he_so + rng.normal(scale=2.0, size=n)
print("dang X", X.shape, "MB", round(X.nbytes / 1e6, 1))

so_lan = 3
for ten, mo in [("Ridge cholesky", Ridge(alpha=1.0, solver="cholesky")),
                ("Ridge saga", Ridge(alpha=1.0, solver="saga", max_iter=2000)),
                ("Lasso cd", Lasso(alpha=0.1, max_iter=5000)),
                ("Lasso chon ngau nhien", Lasso(alpha=0.1, selection="random", max_iter=2000))]:
    t = min(timeit.repeat(lambda: mo.fit(X, y), number=1, repeat=so_lan))
    so_vong = getattr(mo, "n_iter_", None)
    print("%-15s %7.1f ms | n_iter_=%s | so coef khac 0=%d"
          % (ten, t * 1e3, so_vong, int((np.abs(mo.coef_) > 1e-8).sum())))

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore", ConvergenceWarning)

def du_lieu(n=150, seed=7):
    """5 dac trung co ich, 1 cot gan trung voi cot 0, 24 cot nhieu."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 30))
    X[:, 5] = X[:, 0] * 1.01 + rng.normal(0.0, 0.05, n)
    he_so = np.zeros(30)
    he_so[[0, 1, 2, 3, 4]] = [3.0, -2.5, 2.0, 1.5, -1.0]
    y = X @ he_so + rng.normal(0.0, 1.5, n)
    return X, y, he_so

X, y, he_so = du_lieu()
print("dang X", X.shape, "| he so that cua 5 cot dau", he_so[:5].tolist())
cv = KFold(n_splits=5, shuffle=True, random_state=0)

for ten, m in [("OLS", LinearRegression()),
               ("Ridge alpha=5", Ridge(alpha=5.0)),
               ("Ridge alpha=50", Ridge(alpha=50.0)),
               ("Lasso alpha=0.1", Lasso(alpha=0.1, max_iter=100000)),
               ("Lasso alpha=0.3", Lasso(alpha=0.3, max_iter=100000)),
               ("ElasticNet a=0.1 r=0.5", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=100000))]:
    diem = cross_val_score(make_pipeline(StandardScaler(), m), X, y, cv=cv,
                           scoring="neg_mean_absolute_error")
    print("%-23s CV MAE %6.3f +- %5.3f" % (ten, -diem.mean(), diem.std()))

luoi = GridSearchCV(make_pipeline(StandardScaler(), Lasso(max_iter=100000)),
                    {"lasso__alpha": np.logspace(-3, 0, 25)}, cv=cv,
                    scoring="neg_mean_absolute_error").fit(X, y)
print("Lasso alpha tot nhat", round(float(luoi.best_params_["lasso__alpha"]), 4),
      "| CV MAE", round(-luoi.best_score_, 3))
coef = luoi.best_estimator_.named_steps["lasso"].coef_
print("so coef khac 0", int((coef != 0).sum()), "tren", coef.size)
print("coef cot 0 va cot 5 (gan trung)", round(float(coef[0]), 3),
      round(float(coef[5]), 3), "| tong", round(float(abs(coef[0]) + abs(coef[5])), 3))

X_dong = X.copy()
X_dong[:, 0] = X_dong[:, 0] * 1000.0        # ghi chi tieu bang dong thay vi nghin dong
for nhan, Xq in [("nghin dong", X), ("dong", X_dong)]:
    for ten, pipe in [("co scaler", make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=100000))),
                      ("khong scaler", Lasso(alpha=0.1, max_iter=100000))]:
        pipe.fit(Xq, y)
        c = pipe.named_steps["lasso"].coef_ if ten == "co scaler" else pipe.coef_
        print("%-11s %-13s coef cot 0 %10.4f | so coef khac 0 %d"
              % (nhan, ten, c[0], int((c != 0).sum())))
