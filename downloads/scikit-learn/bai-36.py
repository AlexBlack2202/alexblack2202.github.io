# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-pca-tu-huong-phuong-sai-lon-nhat.md
import numpy as np

X = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
mu = X.mean(axis=0)
Xc = X - mu
v = np.array([1, 1]) / np.sqrt(2)
z = Xc @ v
print("trung binh:", mu, "| sau khi tru:", Xc.tolist())
print("chieu len v=(1,1)/sqrt2:", np.round(z, 4).tolist())
print("  so sanh -sqrt2, 0, sqrt2:", np.round([-np.sqrt(2), 0, np.sqrt(2)], 4).tolist())
print("phuong sai cua z (chia n): %.4f | chia n-1: %.4f"
      % (np.mean(z ** 2), np.var(z, ddof=1)))
C = Xc.T @ Xc / len(X)
print("\nma tran hiep phuong sai (chia n):\n", C)
w, V = np.linalg.eigh(C)
print("tri rieng:", np.round(w, 4).tolist(), "-> tong = vet(C) = %.4f" % np.trace(C))
print("vector rieng (cot):\n", np.round(V, 4))
print("ty le phuong sai giu boi PC1: %.4f" % (w[-1] / w.sum()))

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=800, seed=83):
    rng = np.random.default_rng(seed)
    tin_hieu = rng.normal(size=(n, 3))
    nhieu_to = rng.normal(size=(n, 1)) * 20.0     # mot cot nhieu PHUONG SAI RAT LON
    nhieu_nho = rng.normal(size=(n, 6))
    X = np.hstack([nhieu_to, tin_hieu, nhieu_nho])
    z = 1.4 * tin_hieu[:, 0] - 1.1 * tin_hieu[:, 1] + 0.9 * tin_hieu[:, 2] \
        + rng.normal(0, 1.0, n)
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
def auc(pipe):
    pipe.fit(Xtr, ytr)
    return roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])

print("phuong sai tung cot (3 cot dau):", np.round(X.var(axis=0)[:3], 1).tolist())
pca = PCA().fit(StandardScaler().fit_transform(Xtr))
print("ty le phuong sai 5 PC dau (co scaler):",
      np.round(pca.explained_variance_ratio_[:5], 4).tolist())
pca_raw = PCA(n_components=2).fit(Xtr)
print("PC1 tren du lieu CHUA scale chiem %.4f phuong sai"
      % pca_raw.explained_variance_ratio_[0])
print("  |he so cua PC1| lon nhat o cot: %d (cot nhieu to)"
      % np.argmax(np.abs(pca_raw.components_[0])))
print()
for ten, pipe in [
    ("khong PCA, 10 cot", Pipeline([("s", StandardScaler()),
                                     ("m", LogisticRegression(max_iter=1000))])),
    ("PCA 2 PC (co scaler)", Pipeline([("s", StandardScaler()),
                                        ("p", PCA(n_components=2)),
                                        ("m", LogisticRegression(max_iter=1000))])),
    ("PCA 2 PC (KHONG scaler)", Pipeline([("p", PCA(n_components=2)),
                                           ("m", LogisticRegression(max_iter=1000))])),
    ("PCA giu 95% phuong sai", Pipeline([("s", StandardScaler()),
                                          ("p", PCA(n_components=0.95)),
                                          ("m", LogisticRegression(max_iter=1000))])),
]:
    print("%-26s test AUC %.4f" % (ten, auc(pipe)))

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=900, seed=89):
    rng = np.random.default_rng(seed)
    tin_hieu = rng.normal(size=(n, 3)) * 0.35      # tin hieu NHO
    to = rng.normal(size=(n, 1)) * 6.0             # nhieu PHUONG SAI LON
    nho = rng.normal(size=(n, 6))
    X = np.hstack([to, tin_hieu, nho])
    z = 2.6 * tin_hieu[:, 0] - 2.0 * tin_hieu[:, 1] + 1.6 * tin_hieu[:, 2] \
        + rng.normal(0, 1.0, n)
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
Z = StandardScaler().fit_transform(Xtr)
pca = PCA().fit(Z)
cum = np.cumsum(pca.explained_variance_ratio_)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("%-4s %12s %10s %10s" % ("n_PC", "phuong sai%", "CV AUC", "test AUC"))
for k in range(1, 9):
    pipe = Pipeline([("s", StandardScaler()), ("p", PCA(n_components=k)),
                     ("m", LogisticRegression(max_iter=1000))])
    a = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc").mean()
    pipe.fit(Xtr, ytr)
    b = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
    print("%-4d %11.1f%% %10.4f %10.4f" % (k, 100 * cum[k - 1], a, b))
pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=1000))])
a = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc").mean()
pipe.fit(Xtr, ytr)
print("%-4s %11s %10.4f %10.4f" % ("khong", "-", a,
      roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])))
print("\nphuong sai rieng tung cot (truoc scale):", np.round(X.var(axis=0)[:4], 2).tolist())

import timeit
import numpy as np
from sklearn.decomposition import PCA

rng = np.random.default_rng(7)
print("chi phi fit PCA (svd_solver='full', so lan lap 3):")
for n, p in [(1000, 50), (1000, 200), (1000, 800), (5000, 800)]:
    X = rng.normal(size=(n, p))
    t = min(timeit.repeat(lambda: PCA(svd_solver="full").fit(X), number=1, repeat=3))
    print("  n=%5d p=%4d | %7.3f giay" % (n, p, t))
print("\nso sanh solver tren n=5000 p=800:")
X = rng.normal(size=(5000, 800))
for nhan, kw in [("full (tat ca 800 PC)", {"svd_solver": "full"}),
                 ("randomized 20 PC", {"svd_solver": "randomized", "n_components": 20,
                                       "random_state": 0}),
                 ("arpack 20 PC", {"svd_solver": "arpack", "n_components": 20})]:
    t = min(timeit.repeat(lambda: PCA(**kw).fit(X), number=1, repeat=3))
    print("  %-22s %7.3f giay" % (nhan, t))

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=900, seed=89):
    rng = np.random.default_rng(seed)
    tin_hieu = rng.normal(size=(n, 3)) * 0.35
    to = rng.normal(size=(n, 1)) * 6.0
    nho = rng.normal(size=(n, 6))
    X = np.hstack([to, tin_hieu, nho])
    z = 2.6 * tin_hieu[:, 0] - 2.0 * tin_hieu[:, 1] + 1.6 * tin_hieu[:, 2] \
        + rng.normal(0, 1.0, n)
    return X, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = du_lieu()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("%-4s %22s %26s %8s" % ("k", "PCA trong pipeline", "fit PCA tren toan bo X", "lech"))
tot = {}
for k in (2, 4, 8):
    trong = Pipeline([("s", StandardScaler()), ("p", PCA(n_components=k)),
                      ("m", LogisticRegression(max_iter=1000))])
    a = cross_val_score(trong, X, y, cv=cv, scoring="roc_auc").mean()
    Z = PCA(n_components=k).fit_transform(StandardScaler().fit_transform(X))
    b = cross_val_score(LogisticRegression(max_iter=1000), Z, y, cv=cv,
                        scoring="roc_auc").mean()
    tot[k] = a
    print("%-4d %22.4f %26.4f %+8.4f" % (k, a, b, b - a))
base = cross_val_score(Pipeline([("s", StandardScaler()),
                                 ("m", LogisticRegression(max_iter=1000))]),
                       X, y, cv=cv, scoring="roc_auc").mean()
print("baseline khong PCA (CV tren toan bo X): %.4f" % base)
print("k tot nhat trong 2/4/8 theo CV: k=%d voi %.4f -> %s baseline %.4f"
      % (max(tot, key=tot.get), max(tot.values()),
         "van duoi" if max(tot.values()) < base else "hon", base))
