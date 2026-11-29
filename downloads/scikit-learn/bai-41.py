# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-partial-fit-va-hoc-theo-lo.md
import numpy as np

def buoc(w, x, y, eta):
    grad = (w * x - y) * x
    return w - eta * grad, grad

w, x, y, eta = 0.0, 2.0, 6.0, 0.1
print("buoc 0: w = %.4f" % w)
for b in range(1, 6):
    w_moi, g = buoc(w, x, y, eta)
    print("  buoc %d: gradient %+8.4f -> w = %.4f (con cach nghiem %.4f)"
          % (b, g, w_moi, 3.0 - w_moi))
    w = w_moi

print("\nti le quang duong moi buoc = eta * x^2 = %.2f" % (eta * x * x))
print("nghiem dung w* = y/x = %.1f" % (y / x))
assert np.isclose(0 - 0.1 * (0 * 2 - 6) * 2, 1.2)

print("\nneu x lon hon 10 lan (x=20), cung eta:")
w = 0.0
for b in range(1, 5):
    w_moi, g = buoc(w, 20.0, 60.0, eta)
    print("  buoc %d: w = %10.2f" % (b, w_moi))
    w = w_moi
print("eta * x^2 = %.1f -> phan ky" % (eta * 20 * 20))

import numpy as np
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

def du_lieu(n=40000, p=12, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    z = 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3] + 0.5 * np.sin(2 * X[:, 4])
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=17)
Xfit, Xval, yfit, yval = train_test_split(Xtr, ytr, test_size=0.25, stratify=ytr, random_state=17)
sc = StandardScaler().fit(Xfit)
Zfit, Zval, Zte = sc.transform(Xfit), sc.transform(Xval), sc.transform(Xte)
print("n=%d | nhan=1: %.3f | fit %d / val %d / test %d"
      % (len(X), y.mean(), len(yfit), len(yval), len(yte)))

lr = LogisticRegression(max_iter=1000).fit(Zfit, yfit)
print("\nLogisticRegression (hoc 1 lan): val AUC %.4f | test AUC %.4f"
      % (roc_auc_score(yval, lr.predict_proba(Zval)[:, 1]),
         roc_auc_score(yte, lr.predict_proba(Zte)[:, 1])))
sgd_full = SGDClassifier(loss="log_loss", alpha=0.001, random_state=42,
                         learning_rate="constant", eta0=0.01).fit(Zfit, yfit)
print("SGDClassifier.fit (hoc 1 lan): val AUC %.4f | test AUC %.4f"
      % (roc_auc_score(yval, sgd_full.predict_proba(Zval)[:, 1]),
         roc_auc_score(yte, sgd_full.predict_proba(Zte)[:, 1])))

def chay(Zhoc, yhoc, epochs=3, batch=256, eta=0.01, seed=42, m=None):
    m = m or SGDClassifier(loss="log_loss", alpha=0.001, random_state=seed,
                           learning_rate="constant", eta0=eta)
    rng = np.random.default_rng(seed)
    theo_doi = []
    for e in range(epochs):
        o = rng.permutation(len(yhoc))
        for s in range(0, len(o), batch):
            i = o[s:s + batch]
            m.partial_fit(Zhoc[i], yhoc[i], classes=np.array([0, 1]))
        theo_doi.append(roc_auc_score(yval, m.predict_proba(Zval)[:, 1]))
    return m, theo_doi

print("\npartial_fit theo so epoch (batch 256, eta 0,01):")
for e in (1, 3, 10):
    m, d = chay(Zfit, yfit, epochs=e)
    print("  %2d epoch: val AUC %.4f | test AUC %.4f"
          % (e, d[-1], roc_auc_score(yte, m.predict_proba(Zte)[:, 1])))

print("\ntot do hoc (constant, 3 epoch): AUC validation tung epoch")
for eta in (0.001, 0.01, 0.1, 0.5):
    m, d = chay(Zfit, yfit, eta=eta)
    print("  eta=%-6s %s | test %.4f"
          % (eta, np.round(d, 4).tolist(),
             roc_auc_score(yte, m.predict_proba(Zte)[:, 1])))

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

def du_lieu(n=40000, p=12, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    z = 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3] + 0.5 * np.sin(2 * X[:, 4])
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=17)
Xfit, Xval, yfit, yval = train_test_split(Xtr, ytr, test_size=0.25, stratify=ytr, random_state=17)

def chay(Z, yz, epochs=3, batch=256, eta=0.01, alpha=0.001, seed=42, m=None):
    m = m or SGDClassifier(loss="log_loss", alpha=alpha, random_state=seed,
                           learning_rate="constant", eta0=eta)
    rng = np.random.default_rng(seed)
    for e in range(epochs):
        o = rng.permutation(len(yz))
        for s in range(0, len(o), batch):
            i = o[s:s + batch]
            m.partial_fit(Z[i], yz[i], classes=np.array([0, 1]))
    return m

sc_all = StandardScaler().fit(Xfit)
print("1) do nhay theo thu tu lo (eta 0,01, 3 epoch):")
aucs = []
for sd in (0, 1, 2, 3, 4):
    m = chay(sc_all.transform(Xfit), yfit, seed=sd)
    a = roc_auc_score(yte, m.predict_proba(sc_all.transform(Xte))[:, 1])
    aucs.append(a)
    print("  seed %d -> test %.4f" % (sd, a))
print("  trung binh %.4f | do lech chuan %.5f | khoang %.5f"
      % (np.mean(aucs), np.std(aucs), max(aucs) - min(aucs)))

print("\n2) scaler chi hoc tren lo dau (256 dong):")
sc_dau = StandardScaler().fit(Xfit[:256])
print("  trung binh: dung %s | lo dau %s"
      % (np.round(sc_all.mean_[:3], 4).tolist(), np.round(sc_dau.mean_[:3], 4).tolist()))
print("  do lech chuan: dung %s | lo dau %s"
      % (np.round(sc_all.scale_[:3], 4).tolist(), np.round(sc_dau.scale_[:3], 4).tolist()))
for alpha in (0.001, 0.1):
    r = []
    for sc_ in (sc_all, sc_dau):
        m = chay(sc_.transform(Xfit), yfit, alpha=alpha)
        r.append(roc_auc_score(yte, m.predict_proba(sc_.transform(Xte))[:, 1]))
    print("  alpha=%-6s scaler dung %.4f | scaler lech %.4f | chenh %+.4f"
          % (alpha, r[0], r[1], r[1] - r[0]))
m1 = chay(sc_all.transform(Xfit), yfit, alpha=0.1)
m2 = chay(sc_dau.transform(Xfit), yfit, alpha=0.1)
print("  he so 4 dac trung dau: dung %s | lech %s | chenh lon nhat %.3f"
      % (np.round(m1.coef_[0][:4], 3).tolist(), np.round(m2.coef_[0][:4], 3).tolist(),
         np.max(np.abs(m1.coef_ - m2.coef_))))

print("\n3) dich chuyen phan bo: hoc them tren du lieu DOI quan he nhan")
rng = np.random.default_rng(3)
z2 = -1.2 * Xfit[:, 0] + 0.9 * Xfit[:, 1] - 0.7 * Xfit[:, 2] * Xfit[:, 3]
y2 = (rng.random(len(Xfit)) < 1 / (1 + np.exp(-z2))).astype(int)
m = chay(sc_all.transform(Xfit), yfit, epochs=3)
print("  truoc khi troi: test AUC %.4f"
      % roc_auc_score(yte, m.predict_proba(sc_all.transform(Xte))[:, 1]))
for them in (1, 5, 20):
    m = chay(sc_all.transform(Xfit), y2, epochs=them, m=m)
    print("  hoc them %2d epoch tren du lieu moi: test AUC cu %.4f"
          % (them, roc_auc_score(yte, m.predict_proba(sc_all.transform(Xte))[:, 1])))

import timeit
import numpy as np
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.preprocessing import StandardScaler

def du_lieu(n=200000, p=12, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    z = 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3] + 0.5 * np.sin(2 * X[:, 4])
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

X, y = du_lieu()
sc = StandardScaler().fit(X[:50000])
Z = sc.transform(X)
print("n=%d, 12 dac trung" % len(y))

t_fit = min(timeit.repeat(lambda: SGDClassifier(loss="log_loss", alpha=0.001, random_state=42,
                                                learning_rate="constant", eta0=0.01).fit(Z, y),
                          number=1, repeat=3))
print("SGDClassifier.fit 1 lan      : %7.1f ms" % (1000 * t_fit))
t_lr = min(timeit.repeat(lambda: LogisticRegression(max_iter=200).fit(Z, y), number=1, repeat=2))
print("LogisticRegression (200 vong): %7.1f ms" % (1000 * t_lr))

def mot_epoch(batch=256, seed=42):
    m = SGDClassifier(loss="log_loss", alpha=0.001, random_state=seed,
                      learning_rate="constant", eta0=0.01)
    rng = np.random.default_rng(seed)
    o = rng.permutation(len(y))
    for s in range(0, len(o), batch):
        i = o[s:s + batch]
        m.partial_fit(Z[i], y[i], classes=np.array([0, 1]))
    return m

t_ep = min(timeit.repeat(lambda: mot_epoch(), number=1, repeat=2))
print("partial_fit 1 epoch (batch 256): %7.1f ms | so lan cap nhat %d"
      % (1000 * t_ep, int(np.ceil(len(y) / 256))))
print("  ti le fit / 1 epoch: %.2f lan" % (t_fit / t_ep))

print("\nchi phi theo kich thuoc lo (200.000 dong, 1 epoch):")
for batch in (32, 256, 2048, 16384):
    t = min(timeit.repeat(lambda: mot_epoch(batch=batch), number=1, repeat=2))
    print("  batch=%5d: %7.1f ms | %6d lan cap nhat"
          % (batch, 1000 * t, int(np.ceil(len(y) / batch))))
