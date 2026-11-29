# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-learning-curve-va-validation-curve.md
import numpy as np

print("g(n) = s_train(n) - s_valid(n)")
for ty_le, tr, va in [(0.3, 0.95, 0.60), (0.6, 0.85, 0.67), (1.0, 0.80, 0.70)]:
    print("  ty le train %.1f | train %.2f | valid %.2f | khoang cach %.2f"
          % (ty_le, tr, va, tr - va))

def s(n, tran=0.80, bien=0.30):
    return tran - bien / np.sqrt(n)

print("\nDuong cong dang s(n) = 0.80 - 0.30/sqrt(n) (tran tren 0,80):")
for n in (100, 400, 900, 1600, 2500, 10000):
    print("  n = %5d -> valid %.4f" % (n, s(n)))

def n_can(hien_tai, them):
    """So hang can de tang them 'them' tu diem hien tai, voi duong cong tren."""
    tran, bien = 0.80, 0.30
    muc_tieu = s(hien_tai) + them
    if muc_tieu >= tran:
        return None
    return (bien / (tran - muc_tieu)) ** 2

for n0 in (100, 400, 900):
    n1 = n_can(n0, 0.01)
    print("  tu n = %4d (valid %.4f), can them +0,01: n = %s"
          % (n0, s(n0),
             "vo cung (tran la 0,80)" if n1 is None
             else "%d (gap %.1f lan)" % (n1, n1 / n0)))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n=1200, seed=67):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    z = (1.3 * X[:, 0] - 1.0 * X[:, 1] + 0.8 * np.sin(1.7 * X[:, 2])
         + 0.6 * X[:, 0] * X[:, 3] + rng.normal(0, 1.0, n))
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = du_lieu()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
mo_hinh = [
    ("cay khong gioi han", DecisionTreeClassifier(random_state=42)),
    ("cay do sau 3", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("logistic", Pipeline([("s", StandardScaler()),
                           ("m", LogisticRegression(max_iter=1000))])),
]
for ten, mo in mo_hinh:
    sizes, tr, va = learning_curve(mo, X, y, cv=cv, scoring="roc_auc",
        train_sizes=np.linspace(0.1, 1.0, 5), shuffle=True, random_state=42,
        n_jobs=1, error_score="raise")
    print("\n%s:" % ten)
    print("%-8s %9s %9s %9s" % ("n train", "train", "valid", "khoang cach"))
    for i, n in enumerate(sizes):
        print("%-8d %9.4f %9.4f %9.4f"
              % (n, tr[i].mean(), va[i].mean(), tr[i].mean() - va[i].mean()))
    print("  valid tang tu dau den cuoi: %+.4f" % (va[-1].mean() - va[0].mean()))

import numpy as np
from sklearn.model_selection import StratifiedKFold, validation_curve
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n=1200, seed=67):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    z = (1.3 * X[:, 0] - 1.0 * X[:, 1] + 0.8 * np.sin(1.7 * X[:, 2])
         + 0.6 * X[:, 0] * X[:, 3] + rng.normal(0, 1.0, n))
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = du_lieu()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
do_sau = [1, 2, 3, 4, 5, 6, 8, 12, None]
tr, va = validation_curve(DecisionTreeClassifier(random_state=42), X, y,
    param_name="max_depth", param_range=do_sau, cv=cv, scoring="roc_auc",
    n_jobs=1, error_score="raise")
print("%-8s %9s %9s %9s" % ("do sau", "train", "valid", "khoang cach"))
for i, d in enumerate(do_sau):
    print("%-8s %9.4f %9.4f %9.4f"
          % (d, tr[i].mean(), va[i].mean(), tr[i].mean() - va[i].mean()))
i = int(np.argmax(va.mean(axis=1)))
print("do sau tot nhat theo validation: %s voi AUC %.4f" % (do_sau[i], va[i].mean()))
print("train tai do sau do: %.4f | tai do sau 3: %.4f"
      % (tr[i].mean(), tr[do_sau.index(3)].mean()))

import timeit
import numpy as np
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n=1200, seed=67):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    z = (1.3 * X[:, 0] - 1.0 * X[:, 1] + 0.8 * np.sin(1.7 * X[:, 2])
         + 0.6 * X[:, 0] * X[:, 3] + rng.normal(0, 1.0, n))
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = du_lieu()
mo = DecisionTreeClassifier(max_depth=3, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("%-30s %8s %9s %9s" % ("cau hinh", "so fit", "giay", "ms/fit"))
for so_muc in (3, 5, 10):
    def chay():
        learning_curve(mo, X, y, cv=cv, scoring="roc_auc",
                       train_sizes=np.linspace(0.1, 1.0, so_muc),
                       shuffle=True, random_state=42, n_jobs=1,
                       error_score="raise")
    t = min(timeit.repeat(chay, number=1, repeat=3))
    print("%-30s %8d %9.2f %9.2f"
          % ("learning_curve %d muc" % so_muc, so_muc * 5, t,
             t / (so_muc * 5) * 1e3))

import numpy as np
from scipy.optimize import curve_fit
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n, seed=67):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    z = (1.3 * X[:, 0] - 1.0 * X[:, 1] + 0.8 * np.sin(1.7 * X[:, 2])
         + 0.6 * X[:, 0] * X[:, 3] + rng.normal(0, 1.0, n))
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

mo = DecisionTreeClassifier(max_depth=3, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
X, y = du_lieu(1200)
sizes, tr, va = learning_curve(mo, X, y, cv=cv, scoring="roc_auc",
    train_sizes=np.linspace(0.1, 1.0, 5), shuffle=True, random_state=42,
    n_jobs=1, error_score="raise")
v = va.mean(axis=1)

def duong_cong(n, tran, bien, so_mu):
    return tran - bien / n ** so_mu

p, _ = curve_fit(duong_cong, sizes, v, p0=[0.80, 0.30, 0.5], maxfev=20000)
print("khop s(n) = %.3f - %.3f / n^%.3f" % tuple(p))
print("%-8s %9s %9s" % ("n train", "do duoc", "mo hinh khop"))
for n, do_duoc in zip(sizes, v):
    print("%-8d %9.4f %9.4f" % (n, do_duoc, duong_cong(n, *p)))
print("\nngoai suy (chua do):")
for n in (1920, 4800, 7680):
    print("  n = %5d -> du doan %.4f" % (n, duong_cong(n, *p)))
print("\nkiem chung that: hoc lai tren tap lon hon, cung mo hinh, cung cv")
for n in (1200, 4800):
    Xl, yl = du_lieu(n)
    _, trl, val = learning_curve(mo, Xl, yl, cv=cv, scoring="roc_auc",
        train_sizes=[1.0], shuffle=True, random_state=42, n_jobs=1,
        error_score="raise")
    print("  n = %4d -> valid %.4f (train %.4f) | mo hinh du doan %.4f | lech %+.4f"
          % (n, val.mean(), trl.mean(), duong_cong(n, *p),
             duong_cong(n, *p) - val.mean()))
