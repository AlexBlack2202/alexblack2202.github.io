# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-confusion-matrix-precision-recall-f1.md
y_true = [1, 1, 1, 1, 1, 0, 0, 0]
y_pred = [1, 1, 1, 0, 0, 1, 0, 0]

tp = fp = fn = tn = 0
for that, doan in zip(y_true, y_pred):
    if that == 1 and doan == 1:
        tp += 1
    elif that == 0 and doan == 1:
        fp += 1
    elif that == 1 and doan == 0:
        fn += 1
    else:
        tn += 1

p = tp / (tp + fp)
r = tp / (tp + fn)
print("TP FP FN TN", tp, fp, fn, tn)
print("precision", round(p, 4), "recall", round(r, 4))
print("f1 (dieu hoa)", round(2 * tp / (2 * tp + fp + fn), 4))
print("trung binh cong", round((p + r) / 2, 4))
print("accuracy", round((tp + tn) / len(y_true), 4))

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0])
y_pred = np.array([1, 1, 1, 0, 0, 1, 0, 0])

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
print("ma tran nham lan")
print(cm)
tn, fp, fn, tp = cm.ravel()
print("TN FP FN TP", tn, fp, fn, tp)
print("accuracy ", round(float(accuracy_score(y_true, y_pred)), 4))
print("precision", round(float(precision_score(y_true, y_pred)), 4))
print("recall   ", round(float(recall_score(y_true, y_pred)), 4))
print("f1       ", round(float(f1_score(y_true, y_pred)), 4))

print("chuan hoa theo hang (that)")
print(confusion_matrix(y_true, y_pred, labels=[0, 1], normalize="true").round(3))

import numpy as np
from sklearn.metrics import confusion_matrix

y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0])
y_pred = np.array([1, 1, 1, 0, 0, 1, 0, 0])
nhan = [0, 1]

cm_sklearn = confusion_matrix(y_true, y_pred, labels=nhan)
print("sklearn")
print(cm_sklearn)

# 1. cong don tung cap (nhan that, nhan doan) vao mot o
cm_coo = np.zeros((2, 2), dtype=np.int64)
np.add.at(cm_coo, (y_true, y_pred), 1)
print("cong don tung cap")
print(cm_coo)

# 2. mot lan bincount cho ca ma tran
cm_bincount = np.bincount(2 * y_true + y_pred, minlength=4).reshape(2, 2)
print("bincount mot lan")
print(cm_bincount)

print(
    "giong het sklearn:",
    np.array_equal(cm_sklearn, cm_coo),
    np.array_equal(cm_sklearn, cm_bincount),
)

hang = cm_sklearn / cm_sklearn.sum(axis=1, keepdims=True)
print("hang chuan hoa")
print(hang.round(3))
print(
    "duong cheo cua hang = recall tung lop:",
    round(float(hang[0, 0]), 3),
    round(float(hang[1, 1]), 3),
)

import time

import numpy as np
from sklearn.metrics import confusion_matrix

rng = np.random.default_rng(0)
n = 200_000
y_true = rng.integers(0, 2, n)
y_pred = rng.integers(0, 2, n)

def dem_vong_lap(that, doan):
    tp = fp = fn = tn = 0
    for a, b in zip(that, doan):
        if a == 1 and b == 1:
            tp += 1
        elif a == 0 and b == 1:
            fp += 1
        elif a == 1 and b == 0:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn

def dem_bincount(that, doan):
    dem = np.bincount(2 * that + doan, minlength=4)
    return dem[3], dem[1], dem[2], dem[0]  # TP FP FN TN

def do_thoi_gian(ham, lap=5):
    ham()  # mot lan cho am may
    best = None
    for _ in range(lap):
        t0 = time.perf_counter()
        ham()
        dt = time.perf_counter() - t0
        if best is None or dt < best:
            best = dt
    return best

tay = do_thoi_gian(lambda: dem_vong_lap(y_true, y_pred))
nb = do_thoi_gian(lambda: dem_bincount(y_true, y_pred))
sk = do_thoi_gian(lambda: confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("so cap nhan", n)
print("vong lap python", f"{tay:.4f}", "giay")
print("bincount numpy ", f"{nb:.4f}", "giay")
print("sklearn        ", f"{sk:.4f}", "giay")
print("nhanh hon vong lap:", f"{tay / nb:.0f}", "lan (bincount),", f"{tay / sk:.0f}", "lan (sklearn)")
print(
    "bon so giong nhau:",
    dem_vong_lap(y_true, y_pred) == dem_bincount(y_true, y_pred),
)

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(7)
n = 160
visits = rng.integers(0, 6, n)
minutes = rng.integers(2, 45, n)
score = 1.6 * visits + 0.06 * minutes - 6.0 + rng.normal(0, 2.4, n)
y = (score > 0).astype(int)
X = np.column_stack([visits, minutes]).astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=0, stratify=y
)
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
print("classes_", model.classes_.tolist())
proba = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
print("so khach kiem tra", len(y_test), "so khach mua that", int(y_test.sum()))

print("nguong  TP FP FN TN  precision  recall      f1")
for nguong in [0.1, 0.2, 0.3, 0.5, 0.7, 0.8]:
    y_pred = (proba >= nguong).astype(int)
    tp = int(((y_test == 1) & (y_pred == 1)).sum())
    fp = int(((y_test == 0) & (y_pred == 1)).sum())
    fn = int(((y_test == 1) & (y_pred == 0)).sum())
    tn = int(((y_test == 0) & (y_pred == 0)).sum())
    print(
        f"{nguong:5.1f} {tp:4d} {fp:3d} {fn:3d} {tn:3d}"
        f"     {precision_score(y_test, y_pred, zero_division=0):.4f}"
        f"  {recall_score(y_test, y_pred):.4f}"
        f"  {f1_score(y_test, y_pred, zero_division=0):.4f}"
    )

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(7)
n = 160
visits = rng.integers(0, 6, n)
minutes = rng.integers(2, 45, n)
score = 1.6 * visits + 0.06 * minutes - 6.0 + rng.normal(0, 2.4, n)
y = (score > 0).astype(int)
X = np.column_stack([visits, minutes]).astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=0, stratify=y
)
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, list(model.classes_).index(1)]

dem = []
for nguong in [0.1, 0.2, 0.3, 0.5, 0.7, 0.8]:
    y_pred = (proba >= nguong).astype(int)
    fn = int(((y_test == 1) & (y_pred == 0)).sum())
    fp = int(((y_test == 0) & (y_pred == 1)).sum())
    dem.append((nguong, fn, fp))

for nhan, gia_fn, gia_fp in [
    ("FN = 350, FP = 80 (nghin dong)", 350.0, 80.0),
    ("FN = 1200, FP = 80 (nghin dong)", 1200.0, 80.0),
]:
    print(nhan)
    tot_nhat = None
    print("nguong   FN  FP   chi phi")
    for nguong, fn, fp in dem:
        chi_phi = fn * gia_fn + fp * gia_fp
        print(f"{nguong:5.1f} {fn:4d} {fp:3d}   {chi_phi:7.0f}")
        if tot_nhat is None or chi_phi < tot_nhat[1]:
            tot_nhat = (nguong, chi_phi)
    print("nguong re nhat", f"{tot_nhat[0]:.1f}", "chi phi", f"{tot_nhat[1]:.0f}")

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score

y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0])
y_pred = np.array([1, 1, 1, 0, 0, 1, 0, 0])
y_all_positive = np.ones_like(y_true)

print(
    "mo hinh    accuracy",
    f"{accuracy_score(y_true, y_pred):.4f}",
    "precision",
    f"{precision_score(y_true, y_pred):.4f}",
    "recall",
    f"{recall_score(y_true, y_pred):.4f}",
)
print(
    "doan het 1 accuracy",
    f"{accuracy_score(y_true, y_all_positive):.4f}",
    "precision",
    f"{precision_score(y_true, y_all_positive):.4f}",
    "recall",
    f"{recall_score(y_true, y_all_positive):.4f}",
)
