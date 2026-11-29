# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-du-lieu-x-y-va-hop-dong-estimator.md
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class KhachQuayLai(ClassifierMixin, BaseEstimator):
    def __init__(self, la_chan: bool = True):
        self.la_chan = la_chan

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.n_features_in_ = X.shape[1]
        self.phan_bo_ = {int(c): int((y == c).sum()) for c in np.unique(y)}
        self.classes_ = np.unique(y)
        self.nhan_pho_bien_ = int(max(self.phan_bo_, key=self.phan_bo_.get))
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"cần {self.n_features_in_} cột, nhận {X.shape[1]}")
        return np.full(X.shape[0], self.nhan_pho_bien_)


X = [[1.0, 20.0], [2.0, 7.0], [4.0, 2.0]]
estimator = KhachQuayLai().fit(X, [0, 1, 1])
print("tu viet phan bo", estimator.phan_bo_)
print("tu viet predict", estimator.predict([[2.0, 6.0], [5.0, 1.0]]).tolist())
print("tu viet clone", clone(estimator).get_params())

import numpy as np
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

X = np.array([[1., 20.], [2., 7.], [4., 2.]])
y = np.array([0, 1, 1])

scaler = StandardScaler().fit(X)
Z = scaler.transform(X)
model = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X, y)
print("shape", X.shape, y.shape, Z.shape)
print("new customer", model.predict([[3., 4.]]))
print("params", model.get_params()["max_depth"])

from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

model = DecisionTreeClassifier(max_depth=1, random_state=42).fit(
    [[1.0, 20.0], [2.0, 7.0], [4.0, 2.0]], [0, 1, 1]
)
unfitted = clone(model)
print("clone co tree_", hasattr(unfitted, "tree_"))
try:
    check_is_fitted(unfitted)
except Exception as exc:
    print("check_is_fitted chua fit:", type(exc).__name__)
print("sau fit co tree_", hasattr(model, "tree_"))
print("classes_", model.classes_.tolist(), "n_features_in_", model.n_features_in_)
print("set_params max_depth", unfitted.set_params(max_depth=2).max_depth)
print("model goc van la", model.max_depth)

import numpy as np
from sklearn.tree import DecisionTreeClassifier

X6 = np.array([[1., 20.], [2., 7.], [4., 2.], [3., 9.], [5., 1.], [2., 15.]])
y6 = np.array([0, 1, 1, 1, 1, 0])
m6 = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X6, y6)
for i in range(len(X6)):
    trai = m6.predict(X6[[i]]).tolist()
    phai = m6.predict(X6[[i]][:, ::-1]).tolist()
    status = " KHAC" if trai != phai else ""
    print(f"hang {i} dung {trai} dao {phai}{status}")
