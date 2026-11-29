# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-pipeline-ngan-ro-ri-du-lieu.md
import numpy as np

train = np.array([10.0, 20.0])
validation = np.array([100.0])

mu = train.mean()
sigma = train.std()
print("mu train      ", round(float(mu), 4))
print("sigma train   ", round(float(sigma), 4))
print("validation chuan hoa", round(float((validation[0] - mu) / sigma), 4))

ca_ba = np.concatenate([train, validation])
mu_sai = ca_ba.mean()
sigma_sai = ca_ba.std()
print("mu co validation     ", round(float(mu_sai), 4))
print("sigma co validation  ", round(float(sigma_sai), 4))
print("validation chuan hoa sai", round(float((validation[0] - mu_sai) / sigma_sai), 4))

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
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
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)

print("cac buoc", list(pipe.named_steps))
long_nhau = sorted(k for k in pipe.get_params() if "__" in k)
print("so tham so long nhau", len(long_nhau))
print("vi du", long_nhau[3], "va", long_nhau[-1])
print("co scaler_", hasattr(pipe.named_steps["standardscaler"], "mean_"))
print("xac suat 2 khach dau", np.round(pipe.predict_proba(X[:2]), 3).tolist())
pipe.set_params(logisticregression__C=0.01)
print("sau set_params C", pipe.get_params()["logisticregression__C"])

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
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
kq = cross_validate(pipe, X, y, cv=cv, return_estimator=True)

mu_tung_fold = [round(float(e.named_steps["standardscaler"].mean_[0]), 4)
                for e in kq["estimator"]]
scaler_toan_bo = StandardScaler().fit(X)
print("mu dac trung 0 tung fold", mu_tung_fold)
print("mu dac trung 0 tren ca tap", round(float(scaler_toan_bo.mean_[0]), 4))
print("so model duoc fit", len(kq["estimator"]))

import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=120,
    n_features=200,
    n_informative=6,
    n_redundant=0,
    flip_y=0.1,
    random_state=0,
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

# SAI: fit bo chon dac trung tren toan bo X, roi moi cross-validate
chon_truoc = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=10))
X_chon = chon_truoc.fit_transform(X, y)
diem_sai = cross_val_score(
    LogisticRegression(max_iter=1000), X_chon, y, cv=cv, scoring="balanced_accuracy"
)

# DUNG: moi thu nam trong pipeline, moi fold tu fit lai tu dau
day_du = make_pipeline(
    StandardScaler(), SelectKBest(f_classif, k=10), LogisticRegression(max_iter=1000)
)
diem_dung = cross_val_score(day_du, X, y, cv=cv, scoring="balanced_accuracy")

print("chon dac trung truoc CV", np.round(diem_sai, 3).tolist(),
      "trung binh", round(float(diem_sai.mean()), 4))
print("ca trong pipeline     ", np.round(diem_dung, 3).tolist(),
      "trung binh", round(float(diem_dung.mean()), 4))
print("chenh lech", round(float(diem_sai.mean() - diem_dung.mean()), 4))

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
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

diem_sach = cross_val_score(pipe, X, y, cv=cv, scoring="balanced_accuracy")
X_ban = np.column_stack([X, y])  # cot moi = chinh nhan, chi lo ra sau khi da co ket qua
diem_ban = cross_val_score(pipe, X_ban, y, cv=cv, scoring="balanced_accuracy")

print("khong co cot do", np.round(diem_sach, 3).tolist(),
      "trung binh", round(float(diem_sach.mean()), 4))
print("co cot do      ", np.round(diem_ban, 3).tolist(),
      "trung binh", round(float(diem_ban.mean()), 4))

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(3)
n_khach = 60
dac_trung, nhan = make_classification(
    n_samples=n_khach,
    n_features=6,
    n_informative=4,
    n_redundant=0,
    weights=[0.4],
    flip_y=0.25,
    class_sep=0.5,
    random_state=1,
)
# moi khach co bon dong ghi nhan, cung nhan, dac trung chi lech nhau chut it
nhieu = rng.normal(0.0, 0.5, size=(n_khach, 4, 6))
X = (dac_trung[:, None, :] + nhieu).reshape(-1, 6)
y = np.repeat(nhan, 4)
nhom = np.repeat(np.arange(n_khach), 4)

pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
diem_rong = cross_val_score(
    pipe,
    X,
    y,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0),
    scoring="balanced_accuracy",
)
diem_nhom = cross_val_score(
    pipe,
    X,
    y,
    cv=GroupKFold(n_splits=5),
    groups=nhom,
    scoring="balanced_accuracy",
)
print("so dong", X.shape[0], "so khach", n_khach)
print("StratifiedKFold", np.round(diem_rong, 3).tolist(),
      "trung binh", round(float(diem_rong.mean()), 4))
print("GroupKFold     ", np.round(diem_nhom, 3).tolist(),
      "trung binh", round(float(diem_nhom.mean()), 4))
print("chenh lech", round(float(diem_rong.mean() - diem_nhom.mean()), 4))

for ten, cv in [
    ("StratifiedKFold", StratifiedKFold(n_splits=5, shuffle=True, random_state=0)),
    ("GroupKFold", GroupKFold(n_splits=5)),
]:
    trung = 0
    tong = 0
    for train_idx, test_idx in cv.split(X, y, nhom):
        khach_train = set(nhom[train_idx].tolist())
        trung += sum(1 for i in test_idx if nhom[i] in khach_train)
        tong += len(test_idx)
    print(ten, "dong test co khach trung trong train:", trung, "/", tong)
