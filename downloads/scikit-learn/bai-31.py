# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-grid-search-randomized-search-va-ngan-sach.md
import numpy as np

print("N_fit = N_config * K + 1  (dau +1 la lan refit)")
for ten, luoi, K in [
    ("SVM: 3 C x 2 gamma", [3, 2], 3),
    ("SVM: 4 C x 3 gamma x 2 kernel", [4, 3, 2], 5),
    ("rung: 4 so cay x 3 do sau x 5 max_features", [4, 3, 5], 5),
]:
    so_cau_hinh = int(np.prod(luoi))
    print("  %-42s %3d cau hinh x %d fold + 1 = %5d lan fit"
          % (ten, so_cau_hinh, K, so_cau_hinh * K + 1))
print("  %-42s %3d cau hinh x %d fold + 1 = %5d lan fit"
      % ("random search n_iter=20", 20, 5, 20 * 5 + 1))

rng = np.random.default_rng(7)
dai = [(1e-3, 1e2), (1e-3, 1.0), (0.1, 1.0)]
so_bac = [4, 3, 5]
luoi = [np.linspace(a, b, n) for (a, b), n in zip(dai, so_bac)]
ngau_nhien = [rng.uniform(a, b, 20) for a, b in dai]
print("\nso gia tri khac nhau tren moi chieu (60 diem luoi so voi 20 diem ngau nhien):")
print("  luoi        :", [len(np.unique(v)) for v in luoi])
print("  ngau nhien  :", [len(np.unique(v)) for v in ngau_nhien])
print("  tong diem   : luoi %d | ngau nhien %d"
      % (int(np.prod(so_bac)), 20))

import numpy as np
from scipy.stats import loguniform
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def du_lieu(n=1200, seed=53):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    z = (1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.8 * np.sin(1.8 * X[:, 2])
         + 0.5 * X[:, 0] * X[:, 3] + rng.normal(0, 1.0, n))
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
print("train %d | test %d | ty le lop 1 %.3f" % (len(ytr), len(yte), ytr.mean()))
pipe = Pipeline([("scale", StandardScaler()), ("svc", SVC())])
cv = StratifiedKFold(3, shuffle=True, random_state=42)
grid = GridSearchCV(pipe,
                    {"svc__C": [0.1, 1, 10], "svc__gamma": [0.003, 0.01, 0.1]},
                    cv=cv, scoring="roc_auc", n_jobs=1, error_score="raise")
grid.fit(Xtr, ytr)
print("grid   :", grid.best_params_, "best_score_ = %.4f" % grid.best_score_)
print("         %d cau hinh x 3 fold + 1 refit = %d lan fit | tong %.0f ms"
      % (len(grid.cv_results_["params"]),
         len(grid.cv_results_["params"]) * 3 + 1,
         grid.cv_results_["mean_fit_time"].sum() * 3 * 1e3))
print("%-26s %8s %8s %9s" % ("cau hinh", "AUC", "do lech", "fit (ms)"))
o = np.argsort(-grid.cv_results_["mean_test_score"])
for i in o:
    p = grid.cv_results_["params"][i]
    print("%-26s %8.4f %8.4f %9.1f"
          % ("C=%g gamma=%g" % (p["svc__C"], p["svc__gamma"]),
             grid.cv_results_["mean_test_score"][i],
             grid.cv_results_["std_test_score"][i],
             grid.cv_results_["mean_fit_time"][i] * 1e3))
print("   khoang cach cau hinh dau va cuoi: %.4f | do lech trung binh: %.4f"
      % (np.ptp(grid.cv_results_["mean_test_score"]),
         grid.cv_results_["std_test_score"].mean()))
random = RandomizedSearchCV(pipe,
    {"svc__C": loguniform(0.01, 100), "svc__gamma": loguniform(0.001, 1)},
    n_iter=9, cv=cv, scoring="roc_auc", random_state=42, n_jobs=1,
    error_score="raise")
random.fit(Xtr, ytr)
print("random :", {k: round(float(v), 4) for k, v in random.best_params_.items()},
      "best_score_ = %.4f" % random.best_score_)
print("test AUC: grid %.4f | random %.4f | mac dinh C=1 gamma=scale %.4f"
      % (grid.score(Xte, yte), random.score(Xte, yte),
         SVC().fit(StandardScaler().fit_transform(Xtr), ytr).score(
             StandardScaler().fit(Xtr).transform(Xte), yte)))

import numpy as np
from scipy.stats import loguniform
from sklearn.datasets import make_circles
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_circles(n_samples=1000, factor=0.35, noise=0.22, random_state=5)
rng = np.random.default_rng(9)
y = np.where(rng.random(len(y)) < 0.12, 1 - y, y)
cv = StratifiedKFold(3, shuffle=True, random_state=42)
pipe = Pipeline([("s", StandardScaler()), ("svc", SVC())])
print("3 tham so, chi gamma quan trong. Cung ngan sach 9 cau hinh x 3 fold.")
print("%-30s %8s %8s %10s" % ("cach chon", "best CV", "gamma thang", "C thang"))
for ten, Cs, gs in [
    ("luoi A: C 0.1/1/10, g 0.01/1/100", [0.1, 1, 10], [0.01, 1, 100]),
    ("luoi B: C 1/10/100, g 0.03/3/300", [1, 10, 100], [0.03, 3, 300]),
    ("luoi C: C 0.3/3/30, g 0.1/10/1000", [0.3, 3, 30], [0.1, 10, 1000]),
]:
    g = GridSearchCV(pipe, {"svc__C": Cs, "svc__gamma": gs}, cv=cv,
                     scoring="roc_auc", n_jobs=1, error_score="raise").fit(X, y)
    print("%-30s %8.4f %8g %10g" % (ten, g.best_score_,
                                    g.best_params_["svc__gamma"],
                                    g.best_params_["svc__C"]))
for seed in (1, 2, 3):
    r = RandomizedSearchCV(pipe,
        {"svc__C": loguniform(0.1, 100), "svc__gamma": loguniform(0.01, 100)},
        n_iter=9, cv=cv, scoring="roc_auc", random_state=seed, n_jobs=1,
        error_score="raise").fit(X, y)
    print("%-30s %8.4f %8.3f %10.3f"
          % ("ngau nhien seed=%d" % seed, r.best_score_,
             r.best_params_["svc__gamma"], r.best_params_["svc__C"]))

import timeit
import numpy as np
from scipy.stats import loguniform
from sklearn.datasets import make_circles
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_circles(n_samples=1000, factor=0.35, noise=0.22, random_state=5)
rng = np.random.default_rng(9)
y = np.where(rng.random(len(y)) < 0.12, 1 - y, y)
pipe = Pipeline([("s", StandardScaler()), ("svc", SVC())])
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("%-36s %8s %9s %9s" % ("cach chon", "cau hinh", "so fit", "giay"))
for ten, tao, so_fit in [
    ("luoi 3 x 3, cv=5, n_jobs=1", lambda: GridSearchCV(
        pipe, {"svc__C": [0.1, 1, 10], "svc__gamma": [0.01, 1, 100]},
        cv=cv, scoring="roc_auc", n_jobs=1), 9 * 5 + 1),
    ("luoi 5 x 4 = 20, cv=5, n_jobs=1", lambda: GridSearchCV(
        pipe, {"svc__C": [0.1, 0.3, 1, 3, 10],
               "svc__gamma": [0.01, 0.1, 1, 10]},
        cv=cv, scoring="roc_auc", n_jobs=1), 20 * 5 + 1),
    ("ngau nhien n_iter=20, cv=5, n_jobs=1", lambda: RandomizedSearchCV(
        pipe, {"svc__C": loguniform(0.1, 100),
               "svc__gamma": loguniform(0.01, 100)},
        n_iter=20, cv=cv, scoring="roc_auc", random_state=1, n_jobs=1), 20 * 5 + 1),
]:
    t = min(timeit.repeat(lambda: tao().fit(X, y), number=1, repeat=2))
    print("%-36s %8d %9d %9.2f" % (ten, so_fit // 5, so_fit, t))

import numpy as np
from sklearn.datasets import make_circles
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_circles(n_samples=1000, factor=0.35, noise=0.22, random_state=5)
rng = np.random.default_rng(9)
y = np.where(rng.random(len(y)) < 0.12, 1 - y, y)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y,
                                      random_state=42)
pipe = Pipeline([("s", StandardScaler()), ("svc", SVC())])
luoi = {"svc__C": [0.1, 1, 10], "svc__gamma": [0.01, 1, 100]}
print("cung du lieu, chi doi cach chia fold (seed cua StratifiedKFold):")
print("%-6s %9s %-24s %9s" % ("seed", "best CV", "cau hinh thang", "test AUC"))
best, test = [], []
for seed in (1, 2, 3, 4, 5):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    g = GridSearchCV(pipe, luoi, cv=cv, scoring="roc_auc").fit(Xtr, ytr)
    diem_test = g.score(Xte, yte)
    best.append(g.best_score_)
    test.append(diem_test)
    print("%-6d %9.4f %-24s %9.4f"
          % (seed, g.best_score_,
             "C=%g gamma=%g" % (g.best_params_["svc__C"],
                                g.best_params_["svc__gamma"]), diem_test))
print("\nbest CV : trung binh %.4f | do lech %.4f | khoang %.4f"
      % (np.mean(best), np.std(best), np.ptp(best)))
print("test AUC: trung binh %.4f | do lech %.4f | khoang %.4f"
      % (np.mean(test), np.std(test), np.ptp(test)))
print("best CV tru best test trung binh: %.4f" % (np.mean(best) - np.mean(test)))
