# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-hieu-chinh-xac-suat-va-calibration.md
import numpy as np
from sklearn.metrics import brier_score_loss

y = np.array([1, 1, 0, 0])
for ten, p in (("hang 0.8 (qua tu tin)", np.full(4, 0.8)),
               ("hang 0.5", np.full(4, 0.5)),
               ("xac suat that cua tung nguoi", np.array([0.9, 0.7, 0.3, 0.1]))):
    print("%-30s BS = %.4f" % (ten, brier_score_loss(y, p)))

y2 = np.array([1, 0, 1, 0, 1, 0, 0, 0])
p2 = np.array([0.9, 0.9, 0.8, 0.7, 0.7, 0.3, 0.2, 0.2])

def phan_ra(y, p, nguong):
    n = len(y)
    o = y.mean()
    rel = res = 0.0
    for nhom in nguong:
        chon = (p >= nhom[0]) & (p < nhom[1])
        if not chon.any():
            continue
        nk = int(chon.sum())
        ok = y[chon].mean()
        pk = p[chon].mean()
        rel += nk / n * (pk - ok) ** 2
        res += nk / n * (ok - o) ** 2
    return rel, res, o * (1 - o)

print("\nphan ra theo tung gia tri diem (nhom = diem giong nhau):")
rel, res, unc = phan_ra(y2, p2, [(v, v + 1e-9) for v in np.unique(p2)])
print("  reliability %.4f | resolution %.4f | uncertainty %.4f" % (rel, res, unc))
print("  rel - res + unc = %.4f | BS truc tiep = %.4f"
      % (rel - res + unc, brier_score_loss(y2, p2)))

print("\nphan ra voi 2 nhom tho (0.5 la ranh gioi):")
rel, res, unc = phan_ra(y2, p2, [(0.0, 0.5), (0.5, 1.01)])
print("  reliability %.4f | resolution %.4f | uncertainty %.4f" % (rel, res, unc))
print("  rel - res + unc = %.4f | BS truc tiep = %.4f | lech %.4f"
      % (rel - res + unc, brier_score_loss(y2, p2),
         brier_score_loss(y2, p2) - (rel - res + unc)))

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=4000, seed=43, ty_le=0.10):
    """Tin hieu phi tuyen nhe, ty le lop 1 dung 10%."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    z0 = (1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.9 * np.sin(2.2 * X[:, 2])
          + 0.7 * X[:, 0] * X[:, 3] + rng.normal(0.0, 1.0, n))
    thap, cao = -12.0, 12.0
    for _ in range(60):
        giua = (thap + cao) / 2
        if (1 / (1 + np.exp(-(z0 + giua)))).mean() > ty_le:
            cao = giua
        else:
            thap = giua
    p = 1 / (1 + np.exp(-(z0 + giua)))
    return X, (rng.random(n) < p).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
print("so hang %d | ty le lop 1 %.3f (test: %.3f)" % (len(y), y.mean(), yte.mean()))
mo_hinh = [
    ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    ("logistic class_weight=balanced", make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))),
    ("rung 200 cay", RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                            n_jobs=1, random_state=42)),
]
print("%-38s %8s %8s %8s" % ("mo hinh", "Brier", "AUC", "p tb"))
for ten, mo in mo_hinh:
    mo.fit(Xtr, ytr)
    p = mo.predict_proba(Xte)[:, 1]
    print("%-38s %8.4f %8.4f %8.4f" % (ten, brier_score_loss(yte, p),
                                       roc_auc_score(yte, p), p.mean()))
for ten, mo in mo_hinh:
    for cach in ("sigmoid", "isotonic"):
        hc = CalibratedClassifierCV(mo, method=cach, cv=5).fit(Xtr, ytr)
        p = hc.predict_proba(Xte)[:, 1]
        print("%-38s %8.4f %8.4f %8.4f" % ("%s + %s" % (ten, cach),
                                           brier_score_loss(yte, p),
                                           roc_auc_score(yte, p), p.mean()))

import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=4000, seed=43, ty_le=0.10):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    z0 = (1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.9 * np.sin(2.2 * X[:, 2])
          + 0.7 * X[:, 0] * X[:, 3] + rng.normal(0.0, 1.0, n))
    thap, cao = -12.0, 12.0
    for _ in range(60):
        giua = (thap + cao) / 2
        if (1 / (1 + np.exp(-(z0 + giua)))).mean() > ty_le:
            cao = giua
        else:
            thap = giua
    p = 1 / (1 + np.exp(-(z0 + giua)))
    return X, (rng.random(n) < p).astype(int)

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
lech = make_pipeline(StandardScaler(),
                     LogisticRegression(class_weight="balanced",
                                        max_iter=1000)).fit(Xtr, ytr)
sua = CalibratedClassifierCV(lech, method="sigmoid", cv=5).fit(Xtr, ytr)
for ten, p in (("truoc hieu chinh", lech.predict_proba(Xte)[:, 1]),
               ("sau hieu chinh", sua.predict_proba(Xte)[:, 1])):
    print("%s: p trung binh %.4f | ty le lop 1 %.4f" % (ten, p.mean(), yte.mean()))
    for strategy in ("quantile", "uniform"):
        obs, pred = calibration_curve(yte, p, n_bins=4, strategy=strategy)
        print("  %-9s n_bins=4 | du doan %s | quan sat %s"
              % (strategy, np.round(pred, 3).tolist(), np.round(obs, 3).tolist()))
    for nb in (3, 10):
        obs, pred = calibration_curve(yte, p, n_bins=nb, strategy="quantile")
        print("  quantile  n_bins=%-2d | so bin %2d | quan sat %s"
              % (nb, len(obs), np.round(obs, 3).tolist()))
p = sua.predict_proba(Xte)[:, 1]
nguong = np.quantile(p, [0, .25, .5, .75, 1.0])
dem = [int(((p >= nguong[i]) & (p <= nguong[i + 1])).sum()) for i in range(4)]
print("so mau moi bin (quantile, 4 bin):", dem)

import timeit
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

rng = np.random.default_rng(29)
n = 8000
X = rng.normal(size=(n, 10))
y = (X[:, 0] + np.sin(2 * X[:, 1]) - 0.5 * X[:, 2] * X[:, 3]
     + rng.normal(0, 0.8, n) > 0).astype(int)
Xq = rng.normal(size=(2000, 10))
print("%-42s %10s %11s" % ("mo hinh", "fit (ms)", "cham diem"))
for ten, tao, cach in [
    ("rung 100 cay (khong hieu chinh)",
     lambda: RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=42),
     "predict_proba"),
    ("rung 100 cay + sigmoid, cv=5", lambda: CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=42),
        method="sigmoid", cv=5), "predict_proba"),
    ("rung 100 cay + isotonic, cv=5", lambda: CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=42),
        method="isotonic", cv=5), "predict_proba"),
    ("SVC RBF, probability=False", lambda: SVC(random_state=42), "decision_function"),
    ("SVC RBF, probability=True", lambda: SVC(probability=True, random_state=42),
     "predict_proba"),
]:
    t1 = min(timeit.repeat(lambda: tao().fit(X, y), number=1, repeat=2))
    mo = tao().fit(X, y)
    ham = getattr(mo, cach)
    t2 = min(timeit.repeat(lambda: ham(Xq), number=1, repeat=2))
    print("%-42s %9.0fms %8.0f ms" % (ten, t1 * 1e3, t2 * 1e3))

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=4000, seed=43, ty_le=0.10):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    z0 = (1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.9 * np.sin(2.2 * X[:, 2])
          + 0.7 * X[:, 0] * X[:, 3] + rng.normal(0.0, 1.0, n))
    thap, cao = -12.0, 12.0
    for _ in range(60):
        giua = (thap + cao) / 2
        if (1 / (1 + np.exp(-(z0 + giua)))).mean() > ty_le:
            cao = giua
        else:
            thap = giua
    p = 1 / (1 + np.exp(-(z0 + giua)))
    return X, (rng.random(n) < p).astype(int)

LAI = 500.0          # lai gop mot khach quay lai, nghin dong
X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
print("test co %d khach, %d nguoi quay lai | lai that = %.0f nghin dong"
      % (len(yte), yte.sum(), yte.sum() * LAI))
print("%-40s %8s %12s %10s" % ("mo hinh", "Brier", "ky vong (nghin)", "sai so"))
for ten, mo in [
    ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    ("logistic class_weight=balanced", make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))),
    ("rung 200 cay", RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                            n_jobs=1, random_state=42)),
    ("logistic balanced + sigmoid", CalibratedClassifierCV(
        make_pipeline(StandardScaler(),
                      LogisticRegression(class_weight="balanced", max_iter=1000)),
        method="sigmoid", cv=5)),
]:
    mo.fit(Xtr, ytr)
    p = mo.predict_proba(Xte)[:, 1]
    ky_vong = p.sum() * LAI
    print("%-40s %8.4f %12.0f %9.1f%%"
          % (ten, brier_score_loss(yte, p), ky_vong,
             100 * (ky_vong - yte.sum() * LAI) / (yte.sum() * LAI)))
