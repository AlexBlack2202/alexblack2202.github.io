# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-viet-transformer-tuy-chinh-dung-api.md
def chi_tieu_moi_don(chi_tieu, so_don, min_orders=1):
    """Ty le chi tieu tren so don, chan mau so o min_orders."""
    return chi_tieu / max(so_don, min_orders)

khach = [("An", 120.0, 2), ("Binh", 120.0, 6), ("Chi", 120.0, 0)]
for ten, chi, don in khach:
    print("%-5s chi %6.1f nghin, %d don -> moi don %6.2f nghin"
          % (ten, chi, don, chi_tieu_moi_don(chi, don)))
try:
    chi_tieu_moi_don(120.0, 0, min_orders=0)
except ZeroDivisionError as e:
    print("min_orders=0 -> ZeroDivisionError:", e)
print("chan mau so bang 2:", round(chi_tieu_moi_don(120.0, 0, min_orders=2), 2))

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted

class TyLeMoiDon(TransformerMixin, BaseEstimator):
    """Them cot chi tieu moi don = cot 0 / cot 1, chan mau so o min_orders."""

    def __init__(self, min_orders=1):
        self.min_orders = min_orders

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.min_orders <= 0:
            raise ValueError("min_orders phai duong, nhan duoc %r" % (self.min_orders,))
        if X.ndim != 2 or X.shape[1] < 2:
            raise ValueError("X phai la bang 2 chieu co it nhat 2 cot")
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("so cot doi: fit %d, transform %d"
                             % (self.n_features_in_, X.shape[1]))
        ra = np.empty((X.shape[0], X.shape[1] + 1))
        ra[:, :-1] = X
        ra[:, -1] = X[:, 0] / np.maximum(X[:, 1], self.min_orders)
        return ra

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        ten = list(input_features) if input_features is not None else [
            "x%d" % i for i in range(self.n_features_in_)]
        return np.asarray(ten + ["chi_tieu_moi_don"], dtype=object)

X = np.array([[120.0, 2.0], [120.0, 6.0], [90.0, 0.0]])
tf = TyLeMoiDon().fit(X)
ra = tf.transform(X)
print("dang vao", X.shape, "-> dang ra", ra.shape)
print("cot moi", ra[:, -1].tolist())
print("ten cot", tf.get_feature_names_out(["chi_tieu", "so_don"]).tolist())
print("tham so", tf.get_params())
print("X goc khong doi", X[:, 0].tolist())

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

class TyLeMoiDon(TransformerMixin, BaseEstimator):
    def __init__(self, min_orders=1):
        self.min_orders = min_orders

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.min_orders <= 0:
            raise ValueError("min_orders phai duong, nhan duoc %r" % (self.min_orders,))
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("so cot doi: fit %d, transform %d"
                             % (self.n_features_in_, X.shape[1]))
        ra = np.empty((X.shape[0], X.shape[1] + 1))
        ra[:, :-1] = X
        ra[:, -1] = X[:, 0] / np.maximum(X[:, 1], self.min_orders)
        return ra

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        ten = list(input_features) if input_features is not None else [
            "x%d" % i for i in range(self.n_features_in_)]
        return np.asarray(ten + ["chi_tieu_moi_don"], dtype=object)

X = np.array([[120.0, 2.0], [120.0, 6.0], [90.0, 0.0]])
goc = X.copy()

tf = TyLeMoiDon(min_orders=2)
print("clone giu tham so:", clone(tf).get_params())
tf.set_params(min_orders=3).fit(X)
print("sau set_params:", tf.get_params(), "| cot moi", tf.transform(X)[:, -1].tolist())

moi = TyLeMoiDon()
try:
    moi.transform(X)
except NotFittedError as e:
    print("chua fit -> NotFittedError:", str(e)[:52])
try:
    TyLeMoiDon(min_orders=0).fit(X)
except ValueError as e:
    print("min_orders=0 ->", e)
tf2 = TyLeMoiDon().fit(X)
try:
    tf2.transform(np.zeros((2, 5)))
except ValueError as e:
    print("sai so cot ->", e)
print("X goc khong doi:", bool(np.array_equal(X, goc)))

pipe = make_pipeline(TyLeMoiDon(), StandardScaler())
ten = pipe.fit(X).get_feature_names_out(["chi_tieu", "so_don"])
print("ten cot trong pipeline:", ten.tolist())

import timeit
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

class TyLeMoiDon(TransformerMixin, BaseEstimator):
    def __init__(self, min_orders=1):
        self.min_orders = min_orders
    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self
    def transform(self, X):
        check_is_fitted(self)
        X = np.asarray(X, dtype=float)
        ra = np.empty((X.shape[0], X.shape[1] + 1))
        ra[:, :-1] = X
        ra[:, -1] = X[:, 0] / np.maximum(X[:, 1], self.min_orders)
        return ra

rng = np.random.default_rng(1)
n = 500_000
X = np.column_stack([rng.uniform(50, 2000, n), rng.integers(1, 13, n).astype(float)])
print("dang X", X.shape, "MB", round(X.nbytes / 1e6, 1))
tf = TyLeMoiDon().fit(X)

t_tf = min(timeit.repeat(lambda: tf.transform(X), number=1, repeat=3))
t_tron = min(timeit.repeat(lambda: np.column_stack([X, X[:, 0] / X[:, 1]]), number=1, repeat=3))
t_only = min(timeit.repeat(lambda: X[:, 0] / X[:, 1], number=1, repeat=3))
print("transform cua transformer %6.1f ms" % (t_tf * 1e3))
print("np.column_stack            %6.1f ms" % (t_tron * 1e3))
print("chi phep chia              %6.1f ms" % (t_only * 1e3))
ra = tf.transform(X)
print("dang ra", ra.shape, "MB", round(ra.nbytes / 1e6, 1), "| goc con nguyen", X.shape)

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

class TyLeMoiDon(TransformerMixin, BaseEstimator):
    def __init__(self, min_orders=1):
        self.min_orders = min_orders
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.min_orders <= 0:
            raise ValueError("min_orders phai duong")
        self.n_features_in_ = X.shape[1]
        return self
    def transform(self, X):
        check_is_fitted(self)
        X = np.asarray(X, dtype=float)
        ra = np.empty((X.shape[0], X.shape[1] + 1))
        ra[:, :-1] = X
        ra[:, -1] = X[:, 0] / np.maximum(X[:, 1], self.min_orders)
        return ra

def du_lieu(n=2000, seed=4):
    """Nhan phu thuoc chi tieu moi don; tong chi tieu co nhieu rieng."""
    rng = np.random.default_rng(seed)
    so_don = rng.integers(1, 13, n).astype(float)
    moi_don = rng.uniform(20.0, 160.0, n)
    chi_tieu = so_don * moi_don + rng.normal(0.0, 40.0, n)
    logit = (moi_don - 60.0) * 0.04 + rng.normal(0.0, 0.3, n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return np.column_stack([chi_tieu, so_don]), y, moi_don

X, y, that = du_lieu()
print("dang X", X.shape, "| ty le lop 1 %.3f" % float(y.mean()))
mo = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cau_hinh = [
    ("chi chi_tieu + so_don", X),
    ("them chi_tieu_moi_don", np.column_stack([X, X[:, 0] / X[:, 1]])),
    ("chi so_don + ty le", np.column_stack([X[:, 1], X[:, 0] / X[:, 1]])),
    ("dung ty le that (tran)", np.column_stack([X[:, 1], that])),
]
for ten, Xq in cau_hinh:
    diem = cross_val_score(mo(), Xq, y, cv=5, scoring="roc_auc")
    print("%-26s AUC %.4f +- %.4f" % (ten, diem.mean(), diem.std()))
