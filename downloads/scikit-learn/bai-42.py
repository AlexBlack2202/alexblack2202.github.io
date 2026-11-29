# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-luu-pipeline-va-kiem-tra-schema.md
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

COT = ["orders", "recency", "spend"]

def du_lieu(n=6000, seed=11):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(4, n).astype(float)
    recency = rng.gamma(2.0, 15.0, n)
    spend = rng.lognormal(2.4, 0.8, n)
    X = np.column_stack([orders, recency, spend])
    z = 0.55 * orders - 0.06 * recency + 0.9 * np.log1p(spend) - 2.4
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
Xtr, ytr, Xte, yte = X[:4000], y[:4000], X[4000:], y[4000:]
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
sc, clf = pipe[0], pipe[1]
print("mean  =", np.round(sc.mean_, 4).tolist())
print("scale =", np.round(sc.scale_, 4).tolist())
print("coef  =", np.round(clf.coef_[0], 4).tolist(), "| intercept = %.4f" % clf.intercept_[0])

x = Xte[0]
print("\nhang dau:", np.round(x, 3).tolist())
z_std = (x - sc.mean_) / sc.scale_
print("sau chuan hoa:", np.round(z_std, 4).tolist())
logit = float(z_std @ clf.coef_[0] + clf.intercept_[0])
print("logit = %.4f -> p = %.6f" % (logit, 1 / (1 + np.exp(-logit))))
print("thu vien:          p = %.6f" % pipe.predict_proba(Xte[:1])[0, 1])

z_tay = (Xte - sc.mean_) / sc.scale_
p_tay = 1 / (1 + np.exp(-(z_tay @ clf.coef_[0] + clf.intercept_[0])))
d = float(np.max(np.abs(p_tay - pipe.predict_proba(Xte)[:, 1])))
print("\ntinh tay ca %d hang: sai lech lon nhat %.3e" % (len(yte), d))
assert d < 1e-12

import io
import json
import joblib
import numpy as np
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

COT = ["orders", "recency", "spend"]

def du_lieu(n=6000, seed=11):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(4, n).astype(float)
    recency = rng.gamma(2.0, 15.0, n)
    spend = rng.lognormal(2.4, 0.8, n)
    X = np.column_stack([orders, recency, spend])
    z = 0.55 * orders - 0.06 * recency + 0.9 * np.log1p(spend) - 2.4
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
Xtr, ytr, Xte, yte = X[:4000], y[:4000], X[4000:], y[4000:]
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
print("AUC test:", round(roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1]), 4))

artifact = {"pipeline": pipe, "columns": COT, "sklearn_version": sklearn.__version__,
            "units": {"orders": "don", "recency": "ngay", "spend": "nghin dong"},
            "sample": Xte[:5].tolist()}
bo_dem = io.BytesIO()
joblib.dump(artifact, bo_dem)
print("kich thuoc artifact: %d bytes" % len(bo_dem.getvalue()))

back = joblib.load(io.BytesIO(bo_dem.getvalue()))
if back["sklearn_version"] != sklearn.__version__:
    raise RuntimeError("artifact tao bang sklearn %s, dang chay %s"
                       % (back["sklearn_version"], sklearn.__version__))
if back["columns"] != COT:
    raise ValueError("thu tu cot khac luc huan luyen: %s" % back["columns"])

def kiem(Xvao, cot, art):
    if list(cot) != art["columns"]:
        raise ValueError("cot khong khop: %s vs %s" % (list(cot), art["columns"]))
    if not np.all(np.isfinite(Xvao)):
        raise ValueError("co NaN hoac inf")
    if (Xvao[:, 0] < 0).any() or (Xvao[:, 1] < 0).any() or (Xvao[:, 2] <= 0).any():
        raise ValueError("gia tri ngoai mien hop le")
    return Xvao

truoc = pipe.predict_proba(kiem(Xte, COT, artifact))[:, 1]
sau = back["pipeline"].predict_proba(kiem(Xte, COT, back))[:, 1]
d = float(np.max(np.abs(truoc - sau)))
print("round-trip max difference %.3e" % d)
print(json.dumps({"columns": back["columns"], "version": back["sklearn_version"],
                  "units": back["units"]}, ensure_ascii=False))
assert d < 1e-12
assert np.allclose(back["sample"], Xte[:5].tolist())

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

COT = ["orders", "recency", "spend"]

def du_lieu(n=6000, seed=11):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(4, n).astype(float)
    recency = rng.gamma(2.0, 15.0, n)
    spend = rng.lognormal(2.4, 0.8, n)
    X = np.column_stack([orders, recency, spend])
    z = 0.55 * orders - 0.06 * recency + 0.9 * np.log1p(spend) - 2.4
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
Xtr, ytr, Xte, yte = X[:4000], y[:4000], X[4000:], y[4000:]
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
p_dung = pipe.predict_proba(Xte)[:, 1]
print("cot:", COT, "| AUC dung %.4f" % roc_auc_score(yte, p_dung))

def thu(nhan, Xvao):
    try:
        p = pipe.predict_proba(Xvao)[:, 1]
    except Exception as e:
        print("  %-33s -> LOI %s: %s" % (nhan, type(e).__name__, str(e)[:64]))
        return
    print("  %-33s -> AUC %.4f | |dp| max %.3f | doi nhan %d/%d"
          % (nhan, roc_auc_score(yte, p), float(np.max(np.abs(p_dung - p))),
             int(((p > 0.5) != (p_dung > 0.5)).sum()), len(yte)))

print("\nloi schema - cung so cot, khac noi dung:")
thu("doi thu tu cot (0<->2)", Xte[:, [2, 1, 0]])
thu("doi thu tu cot (0<->1)", Xte[:, [1, 0, 2]])
thu("spend tu nghin sang dong", Xte * np.array([1, 1, 1000.0]))
thu("recency tu ngay sang tuan", Xte * np.array([1, 1 / 7.0, 1]))
print("\nloi schema - khac so cot:")
thu("bo 1 cot", Xte[:, :2])
thu("them 1 cot 0", np.column_stack([Xte, np.zeros(len(Xte))]))
Z = Xte.copy(); Z[:, 2] = 0.0
thu("thay spend bang 0", Z)
print("\nkhong co NaN nao trong du lieu gui di: %s" % (not np.isnan(Xte).any()))

# quen luu scaler
sc, clf = pipe[0], pipe[1]
p_quen = clf.predict_proba(Xte)[:, 1]
print("\nquen scaler: AUC %.4f (dung %.4f) | |dp| max %.3f | doi nhan %d/%d"
      % (roc_auc_score(yte, p_quen), roc_auc_score(yte, p_dung),
         float(np.max(np.abs(p_dung - p_quen))),
         int(((p_quen > 0.5) != (p_dung > 0.5)).sum()), len(yte)))

import io
import json
import pickle
import timeit
import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

COT = ["orders", "recency", "spend"]

def du_lieu(n=6000, seed=11):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(4, n).astype(float)
    recency = rng.gamma(2.0, 15.0, n)
    spend = rng.lognormal(2.4, 0.8, n)
    X = np.column_stack([orders, recency, spend])
    z = 0.55 * orders - 0.06 * recency + 0.9 * np.log1p(spend) - 2.4
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
Xtr, ytr = X[:4000], y[:4000]
nho = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
lon = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1).fit(Xtr, ytr)

def kich(model, **kw):
    b = io.BytesIO()
    joblib.dump(model, b, **kw)
    return len(b.getvalue())

print("kich thuoc artifact (bytes):")
for ten, m in (("LogReg + scaler", nho), ("RandomForest 100 cay", lon)):
    print("  %-22s joblib compress=0: %8d | compress=3: %7d | compress=9: %7d"
          % (ten, kich(m), kich(m, compress=3), kich(m, compress=9)))
print("  %-22s pickle protocol 5: %8d" % ("LogReg + scaler",
      len(pickle.dumps(nho, protocol=pickle.HIGHEST_PROTOCOL))))
js = json.dumps({"coef": nho[1].coef_.tolist(), "intercept": nho[1].intercept_.tolist(),
                 "mean": nho[0].mean_.tolist(), "scale": nho[0].scale_.tolist()})
print("  %-22s JSON thuan: %8d" % ("LogReg + scaler", len(js.encode())))

print("\nthoi gian dump/load (ms, nho nhat cua 3 lan):")
for ten, m, kw in (("LogReg compress=0", nho, {}), ("LogReg compress=3", nho, {"compress": 3}),
                   ("RF100 compress=0", lon, {}), ("RF100 compress=3", lon, {"compress": 3})):
    td = min(timeit.repeat(lambda: joblib.dump(m, io.BytesIO(), **kw), number=1, repeat=3))
    b = io.BytesIO(); joblib.dump(m, b, **kw)
    tl = min(timeit.repeat(lambda: joblib.load(io.BytesIO(b.getvalue())), number=1, repeat=3))
    print("  %-20s dump %7.1f | load %7.1f" % (ten, 1000 * td, 1000 * tl))
