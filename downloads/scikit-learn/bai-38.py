# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-dbscan-hdbscan-va-khai-niem-mat-do.md
import numpy as np
from sklearn.cluster import DBSCAN

def dem(diem, eps):
    d = np.abs(diem[:, None] - diem[None, :])
    return (d <= eps).sum(axis=1)

diem = np.array([0.0, 0.1, 0.2, 3.0, 3.1, 3.2, 10.0])
for eps, m in ((0.25, 3), (0.25, 4), (3.2, 3)):
    n = dem(diem, eps)
    lab = DBSCAN(eps=eps, min_samples=m).fit_predict(diem.reshape(-1, 1))
    print("eps=%.2f min_samples=%d: so lang gieng %s | nhan %s"
          % (eps, m, n.tolist(), lab.tolist()))

print("\nchaining: them muoi diem cau noi tu 0,45 den 2,70, cach nhau 0,25")
goc = np.array([0.0, 0.1, 0.2, 3.0, 3.1, 3.2])
cau = np.array([0.45, 0.70, 0.95, 1.20, 1.45, 1.70, 1.95, 2.20, 2.45, 2.70])
for nhan, d in (("khong cau noi", goc), ("co cau noi", np.concatenate([goc, cau]))):
    for eps in (0.26, 0.30):
        lab = DBSCAN(eps=eps, min_samples=3).fit_predict(d.reshape(-1, 1))
        print("%-14s eps=%.2f -> %d cum, noise %d/%d, nhan %s"
              % (nhan, eps, len(set(lab) - {-1}), (lab == -1).sum(), len(d), lab.tolist()))

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import adjusted_rand_score

def du_lieu(n_dac=200, n_thua=200, n_nhieu=120, seed=101):
    rng = np.random.default_rng(seed)
    day = rng.normal(loc=(0, 0), scale=0.35, size=(n_dac, 2))    # cum RAT day
    thua = rng.normal(loc=(4, 4), scale=1.6, size=(n_thua, 2))   # cum THUA
    nhieu = rng.uniform(-4, 9, size=(n_nhieu, 2))                # nen deu
    X = np.vstack([day, thua, nhieu])
    y = np.array([0] * n_dac + [1] * n_thua + [-1] * n_nhieu)
    return X, y

X, y = du_lieu()
print("n=%d | cum day %d diem (sd 0,35) | cum thua %d diem (sd 1,6) | nen nhieu %d"
      % (len(X), (y == 0).sum(), (y == 1).sum(), (y == -1).sum()))
print("%-22s %8s %8s %10s" % ("cau hinh", "so cum", "noise%", "ARI vs that"))
for eps in (0.2, 0.4, 0.7, 1.0, 1.5):
    m = DBSCAN(eps=eps, min_samples=8).fit(X)
    lab = m.labels_
    print("%-22s %8d %7.1f%% %10.4f"
          % ("DBSCAN eps=%.1f m=8" % eps, len(set(lab) - {-1}),
             100 * (lab == -1).mean(), adjusted_rand_score(y, lab)))
for mcs, ms in ((40, 8), (60, 10)):
    h = HDBSCAN(min_cluster_size=mcs, min_samples=ms).fit(X)
    print("%-22s %8d %7.1f%% %10.4f"
          % ("HDBSCAN mcs=%d ms=%d" % (mcs, ms), len(set(h.labels_) - {-1}),
             100 * (h.labels_ == -1).mean(), adjusted_rand_score(y, h.labels_)))

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import adjusted_rand_score

def du_lieu(n_dac=200, n_thua=200, n_nhieu=120, seed=101):
    rng = np.random.default_rng(seed)
    day = rng.normal(loc=(0, 0), scale=0.35, size=(n_dac, 2))
    thua = rng.normal(loc=(4, 4), scale=1.6, size=(n_thua, 2))
    nhieu = rng.uniform(-4, 9, size=(n_nhieu, 2))
    X = np.vstack([day, thua, nhieu])
    y = np.array([0] * n_dac + [1] * n_thua + [-1] * n_nhieu)
    return X, y

X, y = du_lieu()
print("DBSCAN: do nhay quanh eps=1.0 (m=8)")
for eps in (0.85, 0.9, 1.0, 1.1, 1.2, 1.3):
    lab = DBSCAN(eps=eps, min_samples=8).fit_predict(X)
    print("  eps=%.2f -> %d cum | noise %5.1f%% | ARI %.4f"
          % (eps, len(set(lab) - {-1}), 100 * (lab == -1).mean(),
             adjusted_rand_score(y, lab)))
print("\nHDBSCAN: do nhay quanh min_cluster_size")
for mcs in (20, 30, 40, 60, 100):
    lab = HDBSCAN(min_cluster_size=mcs, min_samples=8).fit_predict(X)
    print("  mcs=%3d -> %d cum | noise %5.1f%% | ARI %.4f"
          % (mcs, len(set(lab) - {-1}), 100 * (lab == -1).mean(),
             adjusted_rand_score(y, lab)))

import timeit
import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN

print("chi phi (2 chieu, m=8 / mcs=40):")
for n in (520, 5000, 20000):
    rng = np.random.default_rng(7)
    Xn = rng.normal(size=(n, 2))
    t1 = min(timeit.repeat(lambda: DBSCAN(eps=0.3, min_samples=8).fit(Xn),
                           number=1, repeat=3))
    t2 = min(timeit.repeat(lambda: HDBSCAN(min_cluster_size=40, min_samples=8).fit(Xn),
                           number=1, repeat=3))
    print("  n=%6d | DBSCAN %7.1f ms | HDBSCAN %7.1f ms | HDBSCAN/DBSCAN %.1f lan"
          % (n, 1000 * t1, 1000 * t2, t2 / t1))
