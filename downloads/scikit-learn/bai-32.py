# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-nested-cross-validation-danh-gia-quy-trinh-chon.md
import numpy as np

print("N_fit = K_outer * (N_config * K_inner + 1)")
for ko, nc, ki in [(3, 4, 3), (5, 9, 3), (5, 9, 5), (5, 20, 5)]:
    print("  outer %d x (%2d cau hinh x %d fold + 1) = %4d lan fit"
          % (ko, nc, ki, ko * (nc * ki + 1)))
print("  cung luoi do nhung chi CV phang: 9 cau hinh x 5 fold + 1 = %d lan fit"
      % (9 * 5 + 1))

rng = np.random.default_rng(11)
for N in (1, 4, 20, 100):
    maxes = [rng.normal(0, 1, N).max() for _ in range(20000)]
    print("  N=%3d uoc luong nhieu: max trung binh %+.3f (don vi do lech chuan)"
          % (N, np.mean(maxes)))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=800, seed=61):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    z = (1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.7 * X[:, 2]
         + 0.5 * X[:, 0] * X[:, 3] + rng.normal(0, 1.0, n))
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=1000))])
luoi = {"m__C": [0.01, 0.1, 1, 10]}
inner = StratifiedKFold(3, shuffle=True, random_state=11)
outer = StratifiedKFold(3, shuffle=True, random_state=22)
search = GridSearchCV(pipe, luoi, cv=inner, scoring="roc_auc", n_jobs=1,
                      error_score="raise")
res = cross_validate(search, Xtr, ytr, cv=outer, scoring="roc_auc",
                     n_jobs=1, return_estimator=True)
diem = res["test_score"]
print("AUC tung fold ngoai:", np.round(diem, 4).tolist())
print("nested CV = %.4f +- %.4f" % (diem.mean(), diem.std()))
print("%-8s %10s %14s" % ("fold", "AUC ngoai", "C chon trong fold"))
for i, mo in enumerate(res["estimator"]):
    print("%-8d %10.4f %14s" % (i, diem[i], mo.best_params_["m__C"]))
search.fit(Xtr, ytr)
print("chon tren toan bo dev:", search.best_params_,
      "best_score_ = %.4f" % search.best_score_)
print("test that (mo mot lan): %.4f" % search.score(Xte, yte))
print("so lan fit nested: %d | so lan fit CV phang: %d"
      % (3 * (4 * 3 + 1), 4 * 3 + 1))

import numpy as np
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=200, seed=59, nhieu_nhan=False, p=20):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    z = 1.1 * X[:, 0] - 0.9 * X[:, 1] + rng.normal(0, 1.0, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    if nhieu_nhan:                      # xoa tin hieu: nhan ngau nhien hoan toan
        y = rng.permutation(y)
    return X, y

pipe = Pipeline([("s", StandardScaler()), ("k", KNeighborsClassifier())])
luoi = {"k__n_neighbors": list(range(1, 41))}
inner = StratifiedKFold(5, shuffle=True, random_state=11)
outer = StratifiedKFold(5, shuffle=True, random_state=22)
for ten, nhieu in (("co tin hieu", False), ("nhan ngau nhien", True)):
    X, y = du_lieu(nhieu_nhan=nhieu)
    khong_long = GridSearchCV(pipe, luoi, cv=outer, scoring="roc_auc",
                              n_jobs=1).fit(X, y)
    s = GridSearchCV(pipe, luoi, cv=inner, scoring="roc_auc", n_jobs=1)
    res = cross_validate(s, X, y, cv=outer, scoring="roc_auc", n_jobs=1,
                         return_estimator=True)
    diem = res["test_score"]
    k = [mo.best_params_["k__n_neighbors"] for mo in res["estimator"]]
    print("%-16s khong long %.4f | nested %.4f +- %.4f | lac quan %+.4f"
          % (ten, khong_long.best_score_, diem.mean(), diem.std(),
             khong_long.best_score_ - diem.mean()))
    print("                 k chon tung fold ngoai: %s | k toan bo dev: %d"
          % (k, khong_long.best_params_["k__n_neighbors"]))

import timeit
import numpy as np
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=200, seed=59, p=20):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    z = 1.1 * X[:, 0] - 0.9 * X[:, 1] + rng.normal(0, 1.0, n)
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = du_lieu()
pipe = Pipeline([("s", StandardScaler()), ("k", KNeighborsClassifier())])
luoi = {"k__n_neighbors": list(range(1, 41))}
inner = StratifiedKFold(5, shuffle=True, random_state=11)
outer = StratifiedKFold(5, shuffle=True, random_state=22)
print("chi phi (n=200, KNN, luoi 40 cau hinh):")
for ten, dung_trong, n_fit in [
    ("CV phang (chon va cham cung bo fold)", False, 40 * 5 + 1),
    ("nested CV", True, 5 * (40 * 5 + 1)),
]:
    def chay():
        s = GridSearchCV(pipe, luoi, cv=(inner if dung_trong else outer),
                         scoring="roc_auc", n_jobs=1)
        if dung_trong:
            cross_validate(s, X, y, cv=outer, scoring="roc_auc", n_jobs=1)
        else:
            s.fit(X, y)
    t = min(timeit.repeat(chay, number=1, repeat=2))
    print("  %-38s %5d lan fit | %6.2f giay" % (ten, n_fit, t))

import numpy as np
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=200, seed=59, nhieu_nhan=False, p=20):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    z = 1.1 * X[:, 0] - 0.9 * X[:, 1] + rng.normal(0, 1.0, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    if nhieu_nhan:
        y = rng.permutation(y)
    return X, y

pipe = Pipeline([("s", StandardScaler()), ("k", KNeighborsClassifier())])
luoi = {"k__n_neighbors": list(range(1, 41))}
for ten, nhieu in (("co tin hieu", False), ("nhan ngau nhien", True)):
    X, y = du_lieu(nhieu_nhan=nhieu)
    phang_all, khong_long_all, k_all = [], [], []
    for seed in range(10):
        inner = StratifiedKFold(5, shuffle=True, random_state=100 + seed)
        outer = StratifiedKFold(5, shuffle=True, random_state=200 + seed)
        s = GridSearchCV(pipe, luoi, cv=inner, scoring="roc_auc", n_jobs=1)
        phang_all.append(cross_val_score(s, X, y, cv=outer, scoring="roc_auc",
                                        n_jobs=1).mean())
        f = GridSearchCV(pipe, luoi, cv=outer, scoring="roc_auc", n_jobs=1).fit(X, y)
        khong_long_all.append(f.best_score_)
        k_all.append(f.best_params_["k__n_neighbors"])
    print("\n%s (10 lan lap, moi lan seed khac):" % ten)
    print("  CV khong long: %.4f +- %.4f | nested: %.4f +- %.4f | lac quan %+.4f"
          % (np.mean(khong_long_all), np.std(khong_long_all),
             np.mean(phang_all), np.std(phang_all),
             np.mean(khong_long_all) - np.mean(phang_all)))
    print("  k thang qua 10 lan: %s (trung binh %.1f)"
          % (k_all, np.mean(k_all)))
