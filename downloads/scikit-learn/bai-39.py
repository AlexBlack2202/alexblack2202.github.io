# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-isolation-forest-va-phat-hien-bat-thuong.md
import numpy as np

diem = np.array([0.0, 1.0, 2.0, 3.0, 100.0])

def do_sau(nut, sau=0):
    if len(nut) == 1:
        return {nut[0]: sau}
    cat = (nut.min() + nut.max()) / 2.0
    d = {}
    d.update(do_sau(nut[nut <= cat], sau + 1))
    d.update(do_sau(nut[nut > cat], sau + 1))
    return d

s = do_sau(diem)
print("do sau khi cat tai trung diem:", {float(k): v for k, v in sorted(s.items())})
n = len(diem)
H = sum(1.0 / i for i in range(1, n))
c = 2 * H - 2 * (n - 1) / n
print("c(%d) = 2*H(%d) - 2*(%d)/%d = %.4f" % (n, n - 1, n - 1, n, c))
for k, h in sorted(s.items()):
    print("  diem %5.1f: h=%d -> s = 2^(-%d/%.4f) = %.4f" % (k, h, h, c, 2 ** (-h / c)))

import numpy as np
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(11)
n = 2000
orders = rng.poisson(2.5, n) + 1
spend = rng.gamma(2.0, 90.0, n) + 40 * orders
recency = rng.gamma(2.0, 18.0, n)
X = np.column_stack([orders, recency, spend]).astype(float)

# 40 "gian lan": don rat nhieu, chi tieu rat lon, mua cach day rat lau
gian = np.column_stack([rng.poisson(14, 40) + 5, rng.gamma(2.0, 90.0, 40) + 800,
                        rng.gamma(2.0, 30.0, 40) + 300]).astype(float)
# 60 "ca voi hop le": chi tieu lon nhung hanh vi binh thuong
cao = np.column_stack([rng.poisson(4.0, 60) + 1, rng.gamma(2.0, 18.0, 60),
                       rng.gamma(2.0, 260.0, 60) + 700]).astype(float)
Xa = np.vstack([X, gian, cao])
y = np.array([0] * n + [1] * 40 + [2] * 60)   # 0 thuong, 1 gian, 2 ca voi
print("n=%d | gian lan %d | ca voi hop le %d" % (len(Xa), (y == 1).sum(), (y == 2).sum()))
mo = IsolationForest(n_estimators=150, contamination=0.02,
                     random_state=42, n_jobs=1).fit(Xa)
s = mo.decision_function(Xa)
for ten, gt in (("gian lan", 1), ("ca voi", 2)):
    print("  diem trung binh %-8s %+.4f | ti le bi canh bao %.3f"
          % (ten, s[y == gt].mean(), (mo.predict(Xa[y == gt]) == -1).mean()))
print("  thuong   diem trung binh %+.4f | ti le bi canh bao %.3f"
      % (s[y == 0].mean(), (mo.predict(Xa[y == 0]) == -1).mean()))
print("tong canh bao: %d (contamination 0,02 -> ky vong %d)"
      % ((mo.predict(Xa) == -1).sum(), int(0.02 * len(Xa))))

thu_tu = np.argsort(s)
for muc in (0.02, 0.05, 0.10):
    k = int(muc * len(Xa))
    top = thu_tu[:k]
    print("  ra soat top %4.1f%% (%3d hang): bat %2d/%d gian lan, %2d/%d ca voi, precision %.3f"
          % (100 * muc, k, (y[top] == 1).sum(), (y == 1).sum(),
             (y[top] == 2).sum(), (y == 2).sum(), (y[top] == 1).sum() / k))

import numpy as np
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(11)
n = 2000
X = np.column_stack([rng.poisson(2.5, n) + 1, rng.gamma(2.0, 18.0, n),
                     rng.gamma(2.0, 90.0, n)]).astype(float)

print("contamination chi doi NGUONG, khong doi THU TU:")
for c in (0.01, 0.02, 0.10, 0.20):
    m = IsolationForest(n_estimators=150, contamination=c,
                        random_state=42, n_jobs=1).fit(X)
    lab = m.predict(X)
    print("  c=%.2f -> offset %+.4f | canh bao tren tap hoc %4d (%4.1f%%)"
          % (c, m.offset_, (lab == -1).sum(), 100 * (lab == -1).mean()))

m1 = IsolationForest(n_estimators=150, contamination=0.01,
                     random_state=42, n_jobs=1).fit(X)
m2 = IsolationForest(n_estimators=150, contamination=0.20,
                     random_state=42, n_jobs=1).fit(X)
print("\nscore_samples giong het nhau:", np.allclose(m1.score_samples(X), m2.score_samples(X)))
print("offset: %+.4f vs %+.4f | hieu %.4f" % (m1.offset_, m2.offset_, m2.offset_ - m1.offset_))
print("decision_function = score_samples - offset():",
      np.allclose(m1.decision_function(X), m1.score_samples(X) - m1.offset_))
print("max_samples thuc te:", m1.max_samples_)

ma = IsolationForest(n_estimators=150, contamination="auto",
                     random_state=42, n_jobs=1).fit(X)
print("\ncontamination='auto': offset %+.4f -> canh bao %d/%d (%.1f%%) tren tap hoc"
      % (ma.offset_, (ma.predict(X) == -1).sum(), len(X),
         100 * (ma.predict(X) == -1).mean()))

print("\nhuan luyen tren du lieu SACH so voi lan ca bat thuong:")
gian = np.column_stack([rng.poisson(14, 40) + 5, rng.gamma(2.0, 90.0, 40) + 800,
                        rng.gamma(2.0, 30.0, 40) + 300]).astype(float)
Xa = np.vstack([X, gian])
sach = IsolationForest(n_estimators=150, contamination=0.02,
                       random_state=42, n_jobs=1).fit(X)
lan = IsolationForest(n_estimators=150, contamination=0.02,
                      random_state=42, n_jobs=1).fit(Xa)
print("  fit tren 2000 hang sach : diem gian lan trung binh %+.4f | canh bao %d/40"
      % (sach.decision_function(gian).mean(), (sach.predict(gian) == -1).sum()))
print("  fit tren 2040 hang co lan: diem gian lan trung binh %+.4f | canh bao %d/40"
      % (lan.decision_function(gian).mean(), (lan.predict(gian) == -1).sum()))
print("  so canh bao tren phan BINH THUONG: sach %d | lan %d"
      % ((sach.predict(X) == -1).sum(), (lan.predict(X) == -1).sum()))

import timeit
import numpy as np
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(7)
print("chi phi (3 cot):")
for nn, nt in ((2000, 150), (20000, 150), (2000, 400)):
    Xn = np.column_stack([rng.poisson(2.5, nn) + 1,
                          rng.gamma(2.0, 18.0, nn),
                          rng.gamma(2.0, 90.0, nn)]).astype(float)
    t = min(timeit.repeat(lambda: IsolationForest(n_estimators=nt, random_state=42,
                                                  n_jobs=1).fit(Xn), number=1, repeat=3))
    print("  n=%6d, cay=%3d: %7.1f ms" % (nn, nt, 1000 * t))

print("\nchi phi theo max_samples (n=20000, 150 cay):")
Xn = rng.normal(size=(20000, 3))
for ms in (256, 2000, 20000):
    t = min(timeit.repeat(lambda: IsolationForest(n_estimators=150, max_samples=ms,
                                                  random_state=42, n_jobs=1).fit(Xn),
                          number=1, repeat=3))
    print("  max_samples=%5d: %7.1f ms" % (ms, 1000 * t))
