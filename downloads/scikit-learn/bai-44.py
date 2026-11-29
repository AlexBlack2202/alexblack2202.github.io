# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-tai-lap-thi-nghiem-va-ho-so-mo-hinh.md
import hashlib
import numpy as np

def du_lieu(n=6000, p=3, seed=11):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(4, n).astype(float)
    recency = rng.gamma(2.0, 15.0, n)
    spend = rng.lognormal(2.4, 0.8, n)
    X = np.column_stack([orders, recency, spend])
    z = 0.55 * orders - 0.06 * recency + 0.9 * np.log1p(spend) - 2.4
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

def bam(b):
    return hashlib.sha256(b).hexdigest()

def so_bit_khac(h1, h2):
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")

X, y = du_lieu()
goc = bam(X.tobytes())
X2 = X.copy(); X2[[0, 1]] = X2[[1, 0]]
doi_hang = bam(X2.tobytes())
y2 = y.copy(); y2[0] = 1 - y2[0]

print("hash du lieu goc :", goc[:16], "...")
print("doi cho 2 hang   :", doi_hang[:16], "...")
print("so bit khac: %d/256 (%.1f%%)"
      % (so_bit_khac(goc, doi_hang), 100 * so_bit_khac(goc, doi_hang) / 256))
print("doi 1 nhan -> data hash giu nguyen: %s | label hash doi: %s"
      % (bam(X.tobytes()) == goc, bam(y2.tobytes()) != bam(y.tobytes())))
print("  1 nhan doi -> %d/256 bit cua label hash (%.1f%%)"
      % (so_bit_khac(bam(y.tobytes()), bam(y2.tobytes())),
         100 * so_bit_khac(bam(y.tobytes()), bam(y2.tobytes())) / 256))

print("\ncung du lieu, ba cach serialize:")
for ten, b in (("float64 tobytes", X.tobytes()),
               ("float32 tobytes", X.astype(np.float32).tobytes()),
               ("chuoi van ban 17 chu so", np.array2string(X, precision=17).encode())):
    print("  %-24s %s ..." % (ten, bam(b)[:16]))

import numpy as np
from sklearn.model_selection import train_test_split

def du_lieu(n=6000, p=3, seed=11):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(4, n).astype(float)
    recency = rng.gamma(2.0, 15.0, n)
    spend = rng.lognormal(2.4, 0.8, n)
    X = np.column_stack([orders, recency, spend])
    z = 0.55 * orders - 0.06 * recency + 0.9 * np.log1p(spend) - 2.4
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
idx = np.arange(len(y))

a = train_test_split(idx, test_size=.25, random_state=42, stratify=y)[1]
b = train_test_split(idx, test_size=.25, random_state=42, stratify=y)[1]
print("1) cung seed 42 hai lan: giong het %s" % np.array_equal(a, b))

c = train_test_split(idx, test_size=.25, random_state=None, stratify=y)[1]
d = train_test_split(idx, test_size=.25, random_state=None, stratify=y)[1]
print("   random_state=None hai lan: giong het %s | trung nhau %d/%d"
      % (np.array_equal(c, d), len(set(c) & set(d)), len(c)))

rng = np.random.default_rng(0)
p = rng.permutation(len(y))
yp = y[p]
e = train_test_split(np.arange(len(yp)), test_size=.25, random_state=42, stratify=yp)[1]
e_goc = set(p[e])
print("\n2) dao thu tu hang, VAN dung seed 42: tap test trung %d/%d = %.1f%%"
      % (len(set(a) & e_goc), len(a), 100.0 * len(set(a) & e_goc) / len(a)))

print("\n3) chia lai tu chi so da sap xep khac: so hang trung binh")
for seed in (0, 1, 2):
    pp = np.random.default_rng(seed).permutation(len(y))
    ee = set(pp[train_test_split(np.arange(len(y)), test_size=.25, random_state=42,
                                 stratify=y[pp])[1]])
    print("   dao thu tu bang seed %d -> trung %d/%d = %.1f%%"
          % (seed, len(set(a) & ee), len(a), 100.0 * len(set(a) & ee) / len(a)))

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def du_lieu(n=6000, p=3, seed=11):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(4, n).astype(float)
    recency = rng.gamma(2.0, 15.0, n)
    spend = rng.lognormal(2.4, 0.8, n)
    X = np.column_stack([orders, recency, spend])
    z = 0.55 * orders - 0.06 * recency + 0.9 * np.log1p(spend) - 2.4
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()

def cv(Xd, yd, seed=42, model=None):
    m = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
         if model is None else model)
    k = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_score(m, Xd, yd, cv=k, scoring="roc_auc").mean()

print("nen nhieu do seed chia CV, theo so hang:")
for n in (200, 300, 1000, 6000):
    keep = np.random.default_rng(123).permutation(len(y))[:n]
    v = [cv(X[keep], y[keep], seed=s) for s in range(15)]
    print("  n=%5d: TB %.4f | sd %.4f | khoang %.4f" % (n, np.mean(v), np.std(v), max(v) - min(v)))

print("\nnen nhieu do seed mo hinh (RandomForest 100 cay, n=1000, cung seed chia):")
keep = np.random.default_rng(123).permutation(len(y))[:1000]
v = [cv(X[keep], y[keep],
        model=RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=1))
     for s in range(10)]
print("  10 seed: TB %.4f | sd %.4f | khoang %.4f" % (np.mean(v), np.std(v), max(v) - min(v)))

print("\nso sanh: bo 1% so hang, giu seed chia 42 (n=6000):")
v = []
for s in range(10):
    keep = np.random.default_rng(s).permutation(len(y))[:int(0.99 * len(y))]
    v.append(cv(X[keep], y[keep], seed=42))
print("  10 lan: TB %.4f | sd %.4f | khoang %.4f" % (np.mean(v), np.std(v), max(v) - min(v)))

import hashlib
import json
import platform
import timeit
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split

def du_lieu(n=6000, p=3, seed=11):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(4, n).astype(float)
    recency = rng.gamma(2.0, 15.0, n)
    spend = rng.lognormal(2.4, 0.8, n)
    X = np.column_stack([orders, recency, spend])
    z = 0.55 * orders - 0.06 * recency + 0.9 * np.log1p(spend) - 2.4
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

print("chi phi bam SHA-256 (float64 tobytes):")
for n in (6000, 100000, 1000000):
    A = np.random.default_rng(0).normal(size=(n, 12))
    b = A.tobytes()
    t = min(timeit.repeat(lambda: hashlib.sha256(b).hexdigest(), number=1, repeat=3))
    print("  n=%7d: %8.1f KB | %7.3f ms" % (n, len(b) / 1024, 1000 * t))

X, y = du_lieu()
idx = np.arange(len(y))
tr, te = train_test_split(idx, test_size=.25, random_state=42, stratify=y)
ho_so = {
    "python": platform.python_version(), "sklearn": sklearn.__version__,
    "numpy": np.__version__, "seed": 42,
    "data_sha256": hashlib.sha256(X.tobytes()).hexdigest(),
    "label_sha256": hashlib.sha256(y.tobytes()).hexdigest(),
    "split_sha256": hashlib.sha256(tr.tobytes() + te.tobytes()).hexdigest(),
    "features": ["orders", "recency", "spend"],
    "train_rows": len(tr), "test_rows": len(te),
    "label": "returned during days 31-60", "observation": "days 1-30",
    "scope": "synthetic tutorial only",
}
print("\n" + json.dumps(ho_so, ensure_ascii=False, indent=2))
