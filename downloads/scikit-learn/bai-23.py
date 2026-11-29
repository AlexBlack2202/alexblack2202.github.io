# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-decision-tree-va-gini.md
def gini(dem):
    """dem: danh sach so luong tung lop trong nut."""
    n = sum(dem)
    return 1.0 - sum((k / n) ** 2 for k in dem)

def gini_sau_chia(nut, la_trai, la_phai):
    n = sum(nut)
    return (sum(la_trai) / n) * gini(la_trai) + (sum(la_phai) / n) * gini(la_phai)

nut = [2, 2]
print("nut goc 2/2: gini %.4f" % gini(nut))
for ten, trai, phai in [("chia hoan hao", [2, 0], [0, 2]),
                        ("chia can doi", [3, 1], [1, 3]),
                        ("co lap mot khach", [1, 0], [3, 4])]:
    sau = gini_sau_chia([4, 4], trai, phai)
    print("%-18s gini sau %.4f | giam %.4f" % (ten, sau, gini([4, 4]) - sau))
for nut_nho in ([5, 0], [0, 5], [4, 1], [3, 2]):
    print("  la %s: gini %.4f | p(lop 1) %.2f"
          % (nut_nho, gini(nut_nho), nut_nho[1] / sum(nut_nho)))

import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text

def du_lieu(n=1200, seed=19):
    """Ba dac trung, tin hieu co ca phan tuyen tinh va mot nguong ro rang."""
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    z = (1.4 * (so_don > 6) + 0.9 * (ngay < 20) - 0.6 * (chi_tieu > 500)
         + rng.normal(0.0, 0.8, n) - 0.4)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu]), y

X, y = du_lieu()
print("so hang", len(y), "| ty le lop 1 %.3f" % float(y.mean()))
nho = DecisionTreeClassifier(max_depth=1, random_state=42).fit(
    [[1], [2], [4], [5]], [0, 0, 1, 1])
print("gini goc %.4f | gini cac la %s" % (nho.tree_.impurity[0],
                                          np.round(nho.tree_.impurity[1:], 4).tolist()))
print(export_text(nho, feature_names=["so_don"]))
print("%-8s %-30s %8s %8s" % ("do sau", "bal.acc 5 fold", "trung binh", "so la"))
for depth in (2, 3, 5, 8, None):
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=10, random_state=42)
    s = cross_val_score(tree, X, y, cv=5, scoring="balanced_accuracy")
    tree.fit(X, y)
    print("%-8s %-30s %8.4f %8d"
          % (depth, np.round(s, 3).tolist(), s.mean(), tree.get_n_leaves()))

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n=1200, seed=19):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    z = (1.4 * (so_don > 6) + 0.9 * (ngay < 20) - 0.6 * (chi_tieu > 500)
         + rng.normal(0.0, 0.8, n) - 0.4)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu]), y

X, y = du_lieu()
ten = ["so_don", "ngay", "chi_tieu"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
cay = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42).fit(Xtr, ytr)
t = cay.tree_
print("node_count %d | n_leaves %d | max_depth %d"
      % (t.node_count, cay.get_n_leaves(), cay.get_depth()))
for i in range(min(4, t.node_count)):
    print("  nut %d: cot %s <= %.2f | gini %.4f | value %s | trai %d phai %d"
          % (i, ten[t.feature[i]] if t.feature[i] >= 0 else "-", t.threshold[i],
             t.impurity[i], t.value[i][0].round(1).tolist(),
             t.children_left[i], t.children_right[i]))
print("tong importance %.4f | theo cot %s"
      % (cay.feature_importances_.sum(), np.round(cay.feature_importances_, 3).tolist()))
la = cay.apply(Xte)
print("so la ma test roi vao: %d | so gia tri xac suat khac nhau: %d"
      % (len(np.unique(la)), len(np.unique(cay.predict_proba(Xte)[:, 1].round(6)))))
print("3 xac suat dau:", np.round(cay.predict_proba(Xte[:3])[:, 1], 4).tolist())

sau = DecisionTreeClassifier(random_state=42).fit(Xtr, ytr)
print("cay sau: la %d | bal.acc train %.4f | test %.4f"
      % (sau.get_n_leaves(), balanced_accuracy_score(ytr, sau.predict(Xtr)),
         balanced_accuracy_score(yte, sau.predict(Xte))))
duong = sau.cost_complexity_pruning_path(Xtr, ytr)
print("so alpha tren duong pruning: %d | alpha cuoi %.6f"
      % (len(duong.ccp_alphas), duong.ccp_alphas[-1]))
for a in duong.ccp_alphas[::max(1, len(duong.ccp_alphas) // 5)]:
    c = DecisionTreeClassifier(random_state=42, ccp_alpha=a).fit(Xtr, ytr)
    print("   alpha %.5f | la %3d | bal.acc test %.4f"
          % (a, c.get_n_leaves(), balanced_accuracy_score(yte, c.predict(Xte))))

import timeit
import numpy as np
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n=1200, seed=19):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    z = (1.4 * (so_don > 6) + 0.9 * (ngay < 20) - 0.6 * (chi_tieu > 500)
         + rng.normal(0.0, 0.8, n) - 0.4)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu]), y

def du_lieu_can_bang(n=800, seed=23):
    """Hai cot co suc manh gan bang nhau: tin hieu nam o tong cua chung."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    z = 1.0 * X[:, 0] + 1.0 * X[:, 1] + rng.normal(0.0, 0.9, n)
    y = (z > 0).astype(int)
    return X, y

Xc, yc = du_lieu_can_bang()
ten = ["x1", "x2"]
rng = np.random.default_rng(7)
goc = []
for _ in range(30):
    giu = rng.random(len(yc)) > 0.05
    Xp, yp = Xc[giu], yc[giu].copy()
    doi = rng.random(len(yp)) < 0.02
    yp[doi] = 1 - yp[doi]
    cay = DecisionTreeClassifier(max_depth=2, min_samples_leaf=5, random_state=42).fit(Xp, yp)
    goc.append(ten[cay.tree_.feature[0]])
gia_tri, dem = np.unique(goc, return_counts=True)
print("cot duoc chon o nut goc qua 30 lan:", dict(zip(gia_tri.tolist(), dem.tolist())))

print("%-8s %10s %10s %8s %8s" % ("n", "fit (ms)", "predict (ms)", "so la", "do sau"))
for n in (1000, 8000, 64000):
    Xn, yn = du_lieu(n, seed=5)
    Xq = Xn[:500]
    t1 = min(timeit.repeat(
        lambda: DecisionTreeClassifier(random_state=42).fit(Xn, yn), number=1, repeat=2))
    cay = DecisionTreeClassifier(random_state=42).fit(Xn, yn)
    t2 = min(timeit.repeat(lambda: cay.predict(Xq), number=1, repeat=2))
    print("%-8d %9.1fms %9.1fms %8d %8d"
          % (n, t1 * 1e3, t2 * 1e3, cay.get_n_leaves(), cay.get_depth()))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

def du_lieu(n=1200, seed=19):
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 12, n).astype(float)
    ngay = rng.integers(1, 90, n).astype(float)
    chi_tieu = rng.gamma(2.0, 250.0, n)
    z = (1.4 * (so_don > 6) + 0.9 * (ngay < 20) - 0.6 * (chi_tieu > 500)
         + rng.normal(0.0, 0.8, n) - 0.4)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    return np.column_stack([so_don, ngay, chi_tieu]), y

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
print("huan luyen %d | test %d" % (len(Xtr), len(Xte)))

for ten, mo in [
    ("cay sau (mac dinh)", DecisionTreeClassifier(random_state=42)),
    ("cay do sau 3, la >= 10",
     DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42)),
    ("logistic co chuan hoa",
     make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
]:
    mo.fit(Xtr, ytr)
    tr = balanced_accuracy_score(ytr, mo.predict(Xtr))
    te = balanced_accuracy_score(yte, mo.predict(Xte))
    print("%-28s train %.4f | test %.4f | chenh %+.4f" % (ten, tr, te, te - tr))

luoi = GridSearchCV(DecisionTreeClassifier(random_state=42),
                    {"max_depth": [2, 3, 4, 6, None],
                     "min_samples_leaf": [5, 10, 25, 50]},
                    cv=5, scoring="balanced_accuracy", n_jobs=-1)
luoi.fit(Xtr, ytr)
print("tot nhat:", luoi.best_params_, "| CV %.4f" % luoi.best_score_)
print("test %.4f | so la %d" % (balanced_accuracy_score(yte, luoi.predict(Xte)),
                                luoi.best_estimator_.get_n_leaves()))
cu = luoi.cv_results_
for i in np.argsort(-cu["mean_test_score"])[:5]:
    print("   do sau %-4s la>=%-3d | CV %.4f"
          % (cu["params"][i]["max_depth"], cu["params"][i]["min_samples_leaf"],
             cu["mean_test_score"][i]))
