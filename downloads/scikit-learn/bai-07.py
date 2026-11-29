# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-cross-validation-va-do-bat-dinh.md
diem = [0.60, 0.66, 0.72]
n = len(diem)
trung_binh = sum(diem) / n
tong_binh_phuong = sum((d - trung_binh) ** 2 for d in diem)
phuong_sai = tong_binh_phuong / (n - 1)

print("diem tung fold", diem)
print("trung binh", round(trung_binh, 4))
print("tong binh phuong lech", round(tong_binh_phuong, 6))
print("phuong sai (n-1)", round(phuong_sai, 6), "lech chuan", round(phuong_sai ** 0.5, 6))
print("khoang", round(max(diem) - min(diem), 4))

# tu chia 5 fold kieu xoay vong, moi lop chia deu truoc
nhan = [1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0]
K = 5
fold = [[] for _ in range(K)]
for lop in (0, 1):
    chi_so = [i for i, v in enumerate(nhan) if v == lop]
    for j, i in enumerate(chi_so):
        fold[j % K].append(i)
for k, f in enumerate(fold, 1):
    print("fold", k, "co", len(f), "dong,", sum(nhan[i] for i in f), "dong duong")

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=300,
    n_features=6,
    n_informative=3,
    n_redundant=0,
    weights=[0.25],
    flip_y=0.08,
    class_sep=0.8,
    random_state=1,
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

ket_qua = cross_validate(
    model, X, y, cv=cv, scoring="balanced_accuracy", return_train_score=True
)
train = np.array(ket_qua["train_score"])
test = np.array(ket_qua["test_score"])

print("so fold", len(test))
print("train", train.round(3).tolist())
print("test ", test.round(3).tolist())
print("trung binh test", round(float(test.mean()), 4))
print("lech chuan test", round(float(test.std(ddof=1)), 4))
print(
    "thap nhat - cao nhat",
    round(float(test.min()), 3),
    round(float(test.max()), 3),
)
print("trung binh train", round(float(train.mean()), 4))
print("khoang cach train - test", round(float(train.mean() - test.mean()), 4))

from sklearn.tree import DecisionTreeClassifier

cay = DecisionTreeClassifier(random_state=0)
kq_cay = cross_validate(
    cay, X, y, cv=cv, scoring="balanced_accuracy", return_train_score=True
)
print(
    "cay sau: train",
    round(float(np.mean(kq_cay["train_score"])), 4),
    "test",
    round(float(np.mean(kq_cay["test_score"])), 4),
    "gap",
    round(
        float(np.mean(kq_cay["train_score"]) - np.mean(kq_cay["test_score"])), 4
    ),
)

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=300,
    n_features=6,
    n_informative=3,
    n_redundant=0,
    weights=[0.25],
    flip_y=0.08,
    class_sep=0.8,
    random_state=1,
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
ket_qua = cross_validate(
    model, X, y, cv=cv, scoring="balanced_accuracy", return_train_score=True
)

print("cac khoa", sorted(ket_qua.keys()))
print("so dong moi khoa", len(ket_qua["test_score"]))
print("fit_time (giay)", np.round(ket_qua["fit_time"], 4).tolist())
print("score_time (giay)", np.round(ket_qua["score_time"], 4).tolist())
print("diem trung binh", round(float(np.mean(ket_qua["test_score"])), 4))

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold

X, y = make_classification(
    n_samples=300,
    n_features=6,
    n_informative=3,
    n_redundant=0,
    weights=[0.25],
    flip_y=0.08,
    class_sep=0.8,
    random_state=1,
)
K = 5
so_lop = len(np.unique(y))
lop = np.searchsorted(np.unique(y), y)  # nhan thanh 0, 1, ...
y_order = np.sort(lop)
allocation = np.asarray(
    [np.bincount(y_order[i::K], minlength=so_lop) for i in range(K)]
)

print("so dong moi lop", np.bincount(lop).tolist())
print("so dong moi lop trong tung fold (hang = fold)")
print(allocation)
print("tong theo cot", allocation.sum(axis=0).tolist())

n = len(y)
fold_sizes = np.full(K, n // K, dtype=int)
fold_sizes[: n % K] += 1
print("KFold: so dong moi fold", fold_sizes.tolist(), "tong", int(fold_sizes.sum()))

cv = StratifiedKFold(n_splits=K, shuffle=True, random_state=0)
cat = list(cv.split(X, y))
print("StratifiedKFold: so dong tung fold", [len(t) for _, t in cat])
print("StratifiedKFold: so dong duong tung fold", [int(y[t].sum()) for _, t in cat])

import time

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=300,
    n_features=6,
    n_informative=3,
    n_redundant=0,
    weights=[0.25],
    flip_y=0.08,
    class_sep=0.8,
    random_state=1,
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

print(" K  so fit  trung binh  lech chuan  sai so   giay")
for K in [2, 3, 5, 10]:
    cv = StratifiedKFold(n_splits=K, shuffle=True, random_state=0)
    t0 = time.perf_counter()
    diem = cross_val_score(model, X, y, cv=cv, scoring="balanced_accuracy")
    dt = time.perf_counter() - t0
    lech = float(diem.std(ddof=1))
    print(
        f"{K:2d} {K:8d}  {diem.mean():10.4f}  {lech:10.4f}"
        f"  {lech / np.sqrt(K):7.4f} {dt:6.3f}"
    )

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(
    n_samples=300,
    n_features=6,
    n_informative=3,
    n_redundant=0,
    weights=[0.25],
    flip_y=0.08,
    class_sep=0.8,
    random_state=1,
)
mo_hinh = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "cay nong": DecisionTreeClassifier(max_depth=3, random_state=0),
    "cay sau ": DecisionTreeClassifier(random_state=0),
}

bang = {ten: [] for ten in mo_hinh}
for seed in range(10):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for ten, mh in mo_hinh.items():
        diem = cross_val_score(mh, X, y, cv=cv, scoring="balanced_accuracy")
        bang[ten].append(float(np.mean(diem)))

thang = {ten: 0 for ten in mo_hinh}
for lan in range(10):
    diem_lan = [bang[ten][lan] for ten in mo_hinh]
    thang[list(mo_hinh)[int(np.argmax(diem_lan))]] += 1

print("mo hinh   TB 10 lan  thap nhat  cao nhat  so lan nhat")
for ten in mo_hinh:
    d = np.array(bang[ten])
    print(
        f"{ten}  {d.mean():9.4f}  {d.min():9.4f}  {d.max():9.4f}  {thang[ten]:11d}"
    )

chenh = np.array(bang["cay nong"]) - np.array(bang["logistic"])
print("cay nong - logistic trung binh", round(float(chenh.mean()), 4))
print("so lan cay nong hon logistic", int((chenh > 0).sum()), "tren 10")

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import KFold, StratifiedKFold

X, y = make_classification(
    n_samples=300,
    n_features=6,
    n_informative=3,
    n_redundant=0,
    weights=[0.15],
    flip_y=0.08,
    class_sep=0.8,
    random_state=1,
)
print("ca tap co", int(y.sum()), "dong duong tren", len(y))

for ten, cv in [
    ("KFold          ", KFold(n_splits=5, shuffle=True, random_state=0)),
    ("StratifiedKFold", StratifiedKFold(n_splits=5, shuffle=True, random_state=0)),
]:
    so_duong = [int(y[test].sum()) for _, test in cv.split(X, y)]
    print(ten, "so dong duong trong tung fold", so_duong)
