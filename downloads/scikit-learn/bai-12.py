# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-columntransformer-cho-bang-du-lieu-hon-hop.md
import numpy as np

X = np.array([
    [1.0, 20.0, 500.0, 0.0],
    [2.0, 7.0, 1200.0, 1.0],
    [4.0, np.nan, 800.0, 2.0],
    [3.0, 9.0, np.nan, 1.0],
    [5.0, 1.0, 2000.0, 0.0],
    [2.0, 15.0, 1500.0, 2.0],
])
NUM = [0, 1, 2]

num = X[:, NUM]
med = np.nanmedian(num, axis=0)
filled = np.where(np.isnan(num), med, num)
mu = filled.mean(axis=0)
sd = filled.std(axis=0, ddof=0)
Znum = (filled - mu) / sd

raw = X[:, 3]
known = np.unique(raw)
Zcat = np.column_stack([(raw == lv).astype(float) for lv in known])
Z = np.hstack([Znum, Zcat])

print("trung vi", med.tolist())
print("trung binh", np.round(mu, 4).tolist())
print("do lech chuan", np.round(sd, 4).tolist())
print("nhom kenh hoc duoc", known.tolist())
print("shape", Z.shape)
print("hang 0", np.round(Z[0], 4).tolist())

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(12)
n = 240
orders = rng.poisson(3.0, n).astype(float)
recency = rng.integers(1, 31, n).astype(float)
spend = np.round(rng.gamma(2.0, 400.0, n), 1)
channel = rng.integers(0, 3, n).astype(float)
z = 1.4 - 0.11 * recency + 0.0012 * spend + 0.22 * orders + 0.35 * (channel == 2)
y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
X = np.column_stack([orders, recency, spend, channel])
X[rng.random(n) < 0.12, 1] = np.nan
X[(rng.random(n) < 0.08) & np.isnan(X[:, 1]), 2] = np.nan

num = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
cat = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore"))])
pre = ColumnTransformer([("num", num, [0, 1, 2]), ("cat", cat, [3])], remainder="drop")
pipe = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=1000))]).fit(X, y)

Z = pipe.named_steps["pre"].transform(X)
names = pipe.named_steps["pre"].get_feature_names_out()
print("ten dau ra", len(names), list(names))
print("shape", Z.shape, "so cot so", 3, "so cot kenh", len(np.unique(X[:, 3])))
print("score tren tap hoc", round(pipe.score(X, y), 4))
print("cot dau tien cua hang 0", np.round(Z[0], 4).tolist())

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(12)
n = 60
X = np.column_stack([rng.poisson(3.0, n), rng.integers(1, 31, n),
                     rng.gamma(2.0, 400.0, n), rng.integers(0, 3, n)]).astype(float)
y = (rng.random(n) < 0.5).astype(int)

num = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
cat = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore"))])
pre = ColumnTransformer([("num", num, [0, 1, 2]), ("cat", cat, [3])], remainder="drop").fit(X, y)

print("ten nhanh", [t[0] for t in pre.transformers_])
print("cot dau ra tung nhanh", {k: str(v) for k, v in pre.output_indices_.items()})
print("named_transformers_", list(pre.named_transformers_))
print("tien to ten cot", pre.verbose_feature_names_out)
print("cot vao", pre.n_features_in_, "cot ra", pre.transform(X).shape[1])

import timeit
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(12)
n = 20000
X = np.column_stack([rng.poisson(3.0, n), rng.integers(1, 31, n),
                     rng.gamma(2.0, 400.0, n), rng.integers(0, 3, n)]).astype(float)
X[rng.random(n) < 0.12, 1] = np.nan
y = (rng.random(n) < 0.5).astype(int)

num = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
cat = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore"))])
pre = ColumnTransformer([("num", num, [0, 1, 2]), ("cat", cat, [3])], remainder="drop").fit(X, y)

med = np.nanmedian(X[:, :3], axis=0)
filled = np.where(np.isnan(X[:, :3]), med, X[:, :3])
mu, sd = filled.mean(axis=0), filled.std(axis=0, ddof=0)
known = np.unique(X[:, 3])


def tay():
    Znum = (np.where(np.isnan(X[:, :3]), med, X[:, :3]) - mu) / sd
    Zcat = np.column_stack([(X[:, 3] == lv).astype(float) for lv in known])
    np.hstack([Znum, Zcat])


def thu_vien():
    pre.transform(X)


reps = 10
t1 = min(timeit.repeat(tay, number=reps, repeat=3)) / reps
t2 = min(timeit.repeat(thu_vien, number=reps, repeat=3)) / reps
print("kich thuoc", X.shape, "->", pre.transform(X).shape)
print(f"tay            {t1 * 1e3:.2f} ms/lan")
print(f"ColumnTransformer {t2 * 1e3:.2f} ms/lan")
print(f"thu vien cham hon tay {t2 / t1:.1f} lan")

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def khoi_so():
    return Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])


rng = np.random.default_rng(12)
n = 120
X = np.column_stack([rng.poisson(3.0, n), rng.integers(1, 31, n),
                     rng.gamma(2.0, 400.0, n), rng.integers(0, 3, n)]).astype(float)
y = (rng.random(n) < 0.5).astype(int)
moi = np.array([[3.0, 5.0, 900.0, 9.0]])

nen = ColumnTransformer([("num", khoi_so(), [0, 1, 2]),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), [3])],
                        remainder="drop").fit(X, y)
print("so cot sau bien doi", nen.transform(moi).shape[1])
print("khoi kenh cua kenh la", nen.transform(moi)[0, 3:].tolist())

chat = ColumnTransformer([("num", khoi_so(), [0, 1, 2]),
                          ("cat", OneHotEncoder(handle_unknown="error"), [3])],
                         remainder="drop").fit(X, y)
try:
    chat.transform(moi)
except ValueError as exc:
    print("error ->", type(exc).__name__, "| co 'unknown categories':", "unknown categories" in str(exc))

import numpy as np
from sklearn.compose import ColumnTransformer

rng = np.random.default_rng(12)
n = 60
X = np.column_stack([rng.normal(size=(n, 4)), np.arange(n, dtype=float)])
NUM, CAT = [0, 1, 2], [3]

drop = ColumnTransformer([("num", "passthrough", NUM), ("cat", "passthrough", CAT)], remainder="drop")
keep = ColumnTransformer([("num", "passthrough", NUM), ("cat", "passthrough", CAT)], remainder="passthrough")
print("drop      ", drop.fit_transform(X).shape[1], "cot")
print("passthrough", keep.fit_transform(X).shape[1], "cot")
print("remainder drop", drop.remainder, "->", list(drop.get_feature_names_out()))
print("remainder passthrough", keep.remainder, "->", list(keep.get_feature_names_out()))
