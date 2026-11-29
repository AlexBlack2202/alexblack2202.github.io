# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-voting-stacking-va-du-doan-ngoai-fold.md
import numpy as np

thanh_vien = {"logistic": 0.2, "rung": 0.8}
print("xac suat tung thanh vien:", thanh_vien)
print("trung binh deu      : %.4f" % np.mean(list(thanh_vien.values())))
print("trong so 2:1        : %.4f" % np.average(list(thanh_vien.values()), weights=[2, 1]))
print("trong so 1:2        : %.4f" % np.average(list(thanh_vien.values()), weights=[1, 2]))

truong_hop = [("ca hai dung huong", 0.20, 0.30, 0),
              ("mot dung mot sai", 0.20, 0.95, 1),
              ("ca hai sai", 0.45, 0.85, 1)]
print("%-22s %6s %6s %8s %8s %10s" % ("truong hop", "A", "B", "TB deu", "W 3:1", "nhan that"))
for ten, a, b, nhan in truong_hop:
    tb = (a + b) / 2
    w = (3 * a + b) / 4
    print("%-22s %6.2f %6.2f %8.4f %8.4f %10d | doan TB %d | doan W %d"
          % (ten, a, b, tb, w, nhan, int(tb > 0.5), int(w > 0.5)))

import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n=1500, seed=37):
    """Tin hieu vua tuyen tinh (chi tieu) vua co nguong va tuong tac."""
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    z = (2.0 * chi_tieu / 1000 + 1.1 * (so_don > 6) + 1.0 * (ngay < 20)
         + 1.2 * ((so_don > 6) & (ngay < 20)) + rng.normal(0.0, 1.0, n) - 1.6)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu]), y

X, y = du_lieu()
print("so hang %d | ty le lop 1 %.3f" % (len(y), y.mean()))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
thanh_vien = [
    ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    ("cay sau 3", DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42)),
    ("rung 100 cay", RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                            n_jobs=1, random_state=42)),
]
print("%-22s %10s %10s %10s" % ("mo hinh", "AUC CV", "AUC test", "acc test"))
for ten, mo in thanh_vien:
    cv = cross_val_score(mo, Xtr, ytr, cv=5, scoring="roc_auc").mean()
    mo.fit(Xtr, ytr)
    print("%-22s %10.4f %10.4f %10.4f"
          % (ten, cv, roc_auc_score(yte, mo.predict_proba(Xte)[:, 1]),
             accuracy_score(yte, mo.predict(Xte))))
mem = VotingClassifier(estimators=thanh_vien, voting="soft", n_jobs=1)
print("%-22s %10.4f %10.4f %10.4f"
      % ("vote mem",
         cross_val_score(VotingClassifier(estimators=thanh_vien, voting="soft", n_jobs=1),
                         Xtr, ytr, cv=5, scoring="roc_auc").mean(),
         roc_auc_score(yte, mem.fit(Xtr, ytr).predict_proba(Xte)[:, 1]),
         accuracy_score(yte, mem.predict(Xte))))
cung = VotingClassifier(estimators=thanh_vien, voting="hard", n_jobs=1).fit(Xtr, ytr)
print("%-22s %10s %10s %10.4f"
      % ("vote cung", "khong co", "khong co", accuracy_score(yte, cung.predict(Xte))))
print("vote cung co predict_proba khong:", hasattr(cung, "predict_proba"))

import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n=1500, seed=37):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    z = (2.0 * chi_tieu / 1000 + 1.1 * (so_don > 6) + 1.0 * (ngay < 20)
         + 1.2 * ((so_don > 6) & (ngay < 20)) + rng.normal(0.0, 1.0, n) - 1.6)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu]), y

X, y = du_lieu()
nen = [
    ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    ("cay sau 3", DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42)),
    ("rung 100 cay", RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                            n_jobs=1, random_state=42)),
]
gop = LogisticRegression(max_iter=1000)

# (a) SAI: du doan cua chinh mo hinh da hoc tren toan bo du lieu
M_trong = np.column_stack([mo.fit(X, y).predict_proba(X)[:, 1] for _, mo in nen])

# (b) DUNG: du doan ngoai fold, moi hang do mot mo hinh chua thay no dua ra
M_ngoai = np.zeros((len(y), len(nen)))
for i, (_, mo) in enumerate(nen):
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        mo.fit(X[tr], y[tr])
        M_ngoai[te, i] = mo.predict_proba(X[te])[:, 1]
for ten, M in (("dac trung trong mau (ro ri)", M_trong), ("dac trung ngoai fold", M_ngoai)):
    print("%-28s CV AUC tang gop %.4f"
          % (ten, cross_val_score(gop, M, y, cv=5, scoring="roc_auc").mean()))

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
st = StackingClassifier(estimators=nen, cv=5, final_estimator=gop,
                        stack_method="predict_proba", n_jobs=1)
print("StackingClassifier CV AUC %.4f"
      % cross_val_score(st, Xtr, ytr, cv=5, scoring="roc_auc").mean())
st.fit(Xtr, ytr)
print("StackingClassifier test AUC %.4f | acc %.4f"
      % (roc_auc_score(yte, st.predict_proba(Xte)[:, 1]),
         accuracy_score(yte, st.predict(Xte))))
print("he so tang gop (logistic, cay, rung):",
      np.round(st.final_estimator_.coef_[0], 3).tolist())

import timeit
import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(11)
n = 4000
X = rng.normal(size=(n, 12))
y = (X[:, 0] + 0.8 * np.sin(2 * X[:, 1]) - 0.6 * X[:, 2] * X[:, 3]
     + rng.normal(0, 0.7, n) > 0).astype(int)
Xq = rng.normal(size=(2000, 12))
nen = [
    ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
    ("cay", DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42)),
    ("rung", RandomForestClassifier(n_estimators=50, n_jobs=1, random_state=42)),
]
print("%-30s %10s %11s" % ("mo hinh", "fit (ms)", "predict (ms)"))
for ten, tao in [
    ("mot thanh vien (rung 50 cay)",
     lambda: RandomForestClassifier(n_estimators=50, n_jobs=1, random_state=42)),
    ("vote mem (3 thanh vien)",
     lambda: VotingClassifier(estimators=nen, voting="soft", n_jobs=1)),
    ("stack (3 thanh vien, cv=5)", lambda: StackingClassifier(
        estimators=nen, cv=5, final_estimator=LogisticRegression(max_iter=500), n_jobs=1)),
]:
    t1 = min(timeit.repeat(lambda: tao().fit(X, y), number=1, repeat=2))
    mo = tao().fit(X, y)
    t2 = min(timeit.repeat(lambda: mo.predict_proba(Xq), number=1, repeat=2))
    print("%-30s %9.0fms %10.1fms" % (ten, t1 * 1e3, t2 * 1e3))

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n=1500, seed=37):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    z = (2.0 * chi_tieu / 1000 + 1.1 * (so_don > 6) + 1.0 * (ngay < 20)
         + 1.2 * ((so_don > 6) & (ngay < 20)) + rng.normal(0.0, 1.0, n) - 1.6)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu]), y

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
log = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cay = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42)
rung = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=1, random_state=42)
cau_hinh = [
    ("mot logistic", [("a", clone(log))]),
    ("ba ban sao logistic", [("a", clone(log)), ("b", clone(log)), ("c", clone(log))]),
    ("ba mo hinh khac nhau", [("log", clone(log)), ("cay", clone(cay)),
                              ("rung", clone(rung))]),
]
print("%-24s %10s %10s %10s" % ("cau hinh", "AUC CV", "AUC test", "acc test"))
for ten, ds in cau_hinh:
    v = VotingClassifier(estimators=ds, voting="soft", n_jobs=1)
    cv = cross_val_score(VotingClassifier(estimators=[(t, clone(m)) for t, m in ds],
                                          voting="soft", n_jobs=1),
                         Xtr, ytr, cv=5, scoring="roc_auc").mean()
    v.fit(Xtr, ytr)
    print("%-24s %10.4f %10.4f %10.4f"
          % (ten, cv, roc_auc_score(yte, v.predict_proba(Xte)[:, 1]),
             accuracy_score(yte, v.predict(Xte))))
P = np.column_stack([clone(m).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
                     for m in (log, cay, rung)])
print("tuong quan Pearson giua 3 thanh vien (log, cay, rung):")
print(np.round(np.corrcoef(P.T), 3).tolist())
