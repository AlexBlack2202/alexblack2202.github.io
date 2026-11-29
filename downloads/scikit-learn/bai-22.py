# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-svm-margin-va-kernel-rbf.md
import math

gamma = 0.5
for d2 in (0.0, 1.0, 4.0):
    print("khoang cach binh phuong %.1f -> do giong %.4f" % (d2, math.exp(-gamma * d2)))

diem = [((2.0, 2.0), 1), ((3.0, 2.0), 1), ((0.0, 0.0), 0), ((1.0, 0.0), 0)]

def kiem(w, b):
    """Tra ve (tach dung het khong, khoang cach nho nhat, be rong bien)."""
    chuan = math.sqrt(w[0] ** 2 + w[1] ** 2)
    dung, gan = True, float("inf")
    for x, nhan in diem:
        f = w[0] * x[0] + w[1] * x[1] + b
        if (f > 0) != (nhan == 1):
            dung = False
        gan = min(gan, abs(f) / chuan)
    return dung, gan, 2 * gan

for ten, w, b in [("duong 1: w=(1, 1), b=-3", (1.0, 1.0), -3.0),
                  ("duong 2: w=(1, 0.2), b=-1.5", (1.0, 0.2), -1.5)]:
    dung, gan, rong = kiem(w, b)
    print("%-28s tach dung %-5s | gan nhat %.4f | be rong bien %.4f"
          % (ten, dung, gan, rong))

import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def du_lieu(n=600, seed=17, nhieu=0.35):
    """Bien that luon luon: y = 1 khi x2 > 0.8*sin(2*x1); nhieu chong lan hai ben."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3.0, 3.0, size=(n, 2))
    bien = 0.8 * np.sin(2.0 * X[:, 0])
    y = (X[:, 1] > bien).astype(int)
    lat = rng.random(n) < 0.12                      # 12% nhan bi dao
    y = np.where(lat, 1 - y, y)
    X = X + rng.normal(0.0, nhieu, X.shape)
    return X, y

X, y = du_lieu()
print("so hang", len(y), "| ty le lop 1 %.3f" % float(y.mean()))
print("%-10s %-34s %8s %8s" % ("gamma", "AUC 5 fold", "trung binh", "tong SV"))
for gamma in (0.1, 1.0, 10.0, 100.0):
    pipe = make_pipeline(StandardScaler(), SVC(C=1.0, gamma=gamma))
    s = cross_val_score(pipe, X, y, cv=5, scoring="roc_auc")
    pipe.fit(X, y)
    print("%-10g %-34s %8.4f %8d"
          % (gamma, np.round(s, 3).tolist(), s.mean(), int(pipe[-1].n_support_.sum())))
mo = make_pipeline(StandardScaler(), SVC(C=1.0, gamma=1.0)).fit(X, y)
print("decision_function 3 hang dau:", np.round(mo.decision_function(X[:3]), 4).tolist())
print("n_support_ theo lop:", mo[-1].n_support_.tolist())

import timeit
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def du_lieu(n=600, seed=17, nhieu=0.35):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3.0, 3.0, size=(n, 2))
    y = (X[:, 1] > 0.8 * np.sin(2.0 * X[:, 0])).astype(int)
    y = np.where(rng.random(n) < 0.12, 1 - y, y)
    X = X + rng.normal(0.0, nhieu, X.shape)
    return X, y

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
print("%-8s %-8s %9s %9s" % ("C", "gamma", "AUC train", "AUC test"))
for C in (0.1, 1.0, 100.0):
    for g in (0.1, 1.0, 10.0):
        mo = make_pipeline(StandardScaler(), SVC(C=C, gamma=g)).fit(Xtr, ytr)
        print("%-8g %-8g %9.4f %9.4f"
              % (C, g, roc_auc_score(ytr, mo.decision_function(Xtr)),
                 roc_auc_score(yte, mo.decision_function(Xte))))
lin = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0)).fit(Xtr, ytr)
print("kernel tuyen tinh: AUC test %.4f" % roc_auc_score(yte, lin.decision_function(Xte)))

t_khong = min(timeit.repeat(
    lambda: make_pipeline(StandardScaler(), SVC(C=1, gamma=1)).fit(Xtr, ytr),
    number=1, repeat=2))
t_co = min(timeit.repeat(
    lambda: make_pipeline(StandardScaler(), SVC(C=1, gamma=1, probability=True)).fit(Xtr, ytr),
    number=1, repeat=2))
print("fit khong probability %.0f ms | co probability %.0f ms" % (t_khong * 1e3, t_co * 1e3))
try:
    SVC(C=1, gamma=1).fit(Xtr, ytr).predict_proba(Xte[:3])
except AttributeError as e:
    print("predict_proba ->", e)

import timeit
import numpy as np
from sklearn.svm import LinearSVC, SVC

rng = np.random.default_rng(4)
print("%-8s %-10s %10s %10s %10s %10s"
      % ("n", "so chieu", "SVC fit", "SVC pred", "Lin fit", "Lin pred"))
for n in (1000, 4000, 16000):
    X = rng.normal(size=(n, 20))
    y = (X[:, 0] + 0.5 * X[:, 1] - 0.3 * X[:, 2] + rng.normal(0, 1, n) > 0).astype(int)
    Xq = rng.normal(size=(500, 20))
    svc = SVC(C=1.0, gamma="scale")
    t1 = min(timeit.repeat(lambda: SVC(C=1.0).fit(X, y), number=1, repeat=2))
    svc.fit(X, y)
    t2 = min(timeit.repeat(lambda: svc.predict(Xq), number=1, repeat=2))
    lin = LinearSVC(max_iter=2000)
    t3 = min(timeit.repeat(lambda: LinearSVC(max_iter=2000).fit(X, y), number=1, repeat=2))
    lin.fit(X, y)
    t4 = min(timeit.repeat(lambda: lin.predict(Xq), number=1, repeat=2))
    print("%-8d %-10d %9.0fms %9.1fms %9.0fms %9.1fms"
          % (n, 20, t1 * 1e3, t2 * 1e3, t3 * 1e3, t4 * 1e3))
    print("        support vector: %d / %d (%.1f%%)"
          % (int(svc.n_support_.sum()), n, 100.0 * svc.n_support_.sum() / n))

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def du_lieu(n=1200, seed=17, nhieu=0.35):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3.0, 3.0, size=(n, 2))
    y = (X[:, 1] > 0.8 * np.sin(2.0 * X[:, 0])).astype(int)
    y = np.where(rng.random(n) < 0.12, 1 - y, y)
    X = X + rng.normal(0.0, nhieu, X.shape)
    return X, y

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
print("huan luyen %d | test %d" % (len(Xtr), len(Xte)))

mac_dinh = make_pipeline(StandardScaler(), SVC()).fit(Xtr, ytr)
auc_md = roc_auc_score(yte, mac_dinh.decision_function(Xte))
print("mac dinh SVC(): AUC test %.4f" % auc_md)

luoi = GridSearchCV(make_pipeline(StandardScaler(), SVC()),
                    {"svc__C": [0.1, 1.0, 10.0, 100.0],
                     "svc__gamma": [0.1, 1.0, 10.0]},
                    cv=5, scoring="roc_auc", n_jobs=-1)
luoi.fit(Xtr, ytr)
print("tot nhat:", luoi.best_params_, "| AUC CV %.4f" % luoi.best_score_)
auc_tot = roc_auc_score(yte, luoi.decision_function(Xte))
print("AUC test %.4f | chenh so mac dinh %+.4f" % (auc_tot, auc_tot - auc_md))
cu = luoi.cv_results_
for i in range(0, len(cu["params"]), 3):
    print("   C=%-6g gamma=%-5g | CV %.4f"
          % (cu["params"][i]["svc__C"], cu["params"][i]["svc__gamma"],
             cu["mean_test_score"][i]))
