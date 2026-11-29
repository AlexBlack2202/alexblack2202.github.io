# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-logistic-regression-va-log-odds.md
import math

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

def mat_mat(p, y):
    """Mat mat log loss cho mot quan sat: -[y*ln p + (1-y)*ln(1-p)]."""
    p = min(max(p, 1e-12), 1 - 1e-12)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))

for z in (-math.log(3), 0.0, math.log(3)):
    p = sigmoid(z)
    print("z %7.4f -> p %.4f | odds %.4f | log-odds %.4f"
          % (z, p, p / (1 - p), math.log(p / (1 - p))))
print()
for p in (0.25, 0.75):
    print("nhan 1, p=%.2f -> mat mat %.4f | nhan 0 -> %.4f"
          % (p, mat_mat(p, 1), mat_mat(p, 0)))
print("tang z them 1 don vi: odds nhan", round(math.exp(1), 4))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=2000, seed=7):
    """Ba dac trung chuan hoa; nhan sinh tu mot logit tuyen tinh."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    that = np.array([0.8, -1.2, 0.5])
    z = X @ that - 0.3
    p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(n) < p).astype(int)
    return X, y, that

X, y, that = du_lieu()
cat = int(0.7 * len(y))
Xtr, Xte, ytr, yte = X[:cat], X[cat:], y[:cat], y[cat:]
print("so hang", len(y), "| ty le lop 1 %.3f" % float(y.mean()))
print("%-8s %-38s %8s %9s %8s" % ("C", "he so", "|w|", "AUC", "logloss"))
for C in (0.01, 1.0, 100.0):
    mo = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)).fit(Xtr, ytr)
    w = mo[-1].coef_[0]
    p = mo.predict_proba(Xte)[:, 1]
    print("%-8g %-38s %8.3f %9.4f %8.4f"
          % (C, np.round(w, 3).tolist(), float(np.linalg.norm(w)),
             roc_auc_score(yte, p), log_loss(yte, p)))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

def du_lieu(n=2000, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    z = X @ np.array([0.8, -1.2, 0.5]) - 0.3
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
cat = int(0.7 * len(y))
Xtr, Xte, ytr, yte = X[:cat], X[cat:], y[:cat], y[cat:]

print("%-18s %-34s %8s %8s %6s" % ("cau hinh", "he so", "|w|", "logloss", "vong"))
for ten, kw in [("penalty=None", dict(penalty=None)),
                ("C=1 (mac dinh)", dict(C=1.0)),
                ("C=0.01", dict(C=0.01))]:
    mo = LogisticRegression(max_iter=1000, **kw).fit(Xtr, ytr)
    p = mo.predict_proba(Xte)[:, 1]
    print("%-18s %-34s %8.3f %8.4f %6d"
          % (ten, np.round(mo.coef_[0], 3).tolist(), float(np.linalg.norm(mo.coef_)),
             log_loss(yte, p), mo.n_iter_[0]))

mo = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
p1 = mo.predict_proba(Xte)[:, 1]
print("predict == (p>=0.5):", bool(np.array_equal(mo.predict(Xte), (p1 >= 0.5).astype(int))))
print("classes_:", mo.classes_.tolist())

nhan = np.where(y == 1, "quay_lai", "roi_di")
mo2 = LogisticRegression(max_iter=1000).fit(Xtr, nhan[:cat])
print("classes_ chuoi:", mo2.classes_.tolist(), "| thu tu xac suat theo classes_")
print("tong xac suat moi dong:", float(np.abs(mo2.predict_proba(Xte[:3]).sum(axis=1) - 1).max()))

import timeit
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(3)
n, p = 200_000, 20
X = rng.normal(size=(n, p))
z = X[:, :5] @ np.array([0.9, -0.7, 0.5, 0.3, -0.4]) - 0.2
y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
print("dang X", X.shape, "MB", round(X.nbytes / 1e6, 1), "| ty le lop 1 %.3f" % float(y.mean()))

for ten, kw in [("lbfgs", dict(solver="lbfgs", max_iter=1000)),
                ("liblinear", dict(solver="liblinear", max_iter=1000)),
                ("saga", dict(solver="saga", max_iter=1000, tol=1e-3))]:
    t = min(timeit.repeat(lambda: LogisticRegression(**kw).fit(X, y), number=1, repeat=2))
    mo = LogisticRegression(**kw).fit(X, y)
    print("%-10s %7.0f ms | vong %4d | |w| %.3f | train acc %.4f"
          % (ten, t * 1e3, mo.n_iter_[0], float(np.linalg.norm(mo.coef_)),
             float(mo.score(X, y))))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

def du_lieu(n=4000, seed=11):
    """Khach quay lai hiem (khoang 25%); ba dac trung chuan hoa."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    z = X @ np.array([0.9, -1.1, 0.4]) - 1.3
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
cat = int(0.7 * len(y))
Xtr, ytr, Xva, yva = X[:cat], y[:cat], X[cat:], y[cat:]
mo = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
p = mo.predict_proba(Xva)[:, 1]
print("validation %d hang | ty le lop 1 %.3f | AUC %.4f | logloss %.4f"
      % (len(yva), float(yva.mean()), roc_auc_score(yva, p), log_loss(yva, p)))

CP_NN, CP_DF = 200, 120   # nghin dong: bo sot mot khach quay lai / goi nham mot khach
print("%-8s %6s %6s %7s %8s %9s" % ("nguong", "goi", "dung", "prec", "recall", "chi phi"))
tot = []
for nguong in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
    du = p >= nguong
    tp = int((du & (yva == 1)).sum()); fp = int((du & (yva == 0)).sum())
    fn = int((~du & (yva == 1)).sum())
    chi_phi = fn * CP_NN + fp * CP_DF
    tot.append((nguong, chi_phi))
    print("%-8.2f %6d %6d %7.3f %8.3f %9d"
          % (nguong, int(du.sum()), tp, tp / max(tp + fp, 1), tp / max(tp + fn, 1), chi_phi))
print("nguong re nhat:", min(tot, key=lambda t: t[1]))

ngan_sach = 250
top = np.argsort(-p)[:ngan_sach]
goi = np.zeros(len(p), dtype=bool); goi[top] = True
tp = int((goi & (yva == 1)).sum()); fp = int((goi & (yva == 0)).sum())
fn = int((~goi & (yva == 1)).sum())
print("ngan sach %d cuoc goi: prec %.3f | recall %.3f | chi phi %d"
      % (ngan_sach, tp / max(tp + fp, 1), tp / max(tp + fn, 1), fn * CP_NN + fp * CP_DF))
