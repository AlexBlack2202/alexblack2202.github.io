# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-kmeans-va-phan-nhom-khach-hang.md
import itertools
import numpy as np
from sklearn.cluster import KMeans

diem = np.array([0.0, 6, 7, 8, 10, 11, 18, 19])
X = diem.reshape(-1, 1)

# 1) toi uu toan cuc: liet ke ca 254 cach chia thanh 2 nhom
best = None
for mask in itertools.product([0, 1], repeat=len(diem)):
    if len(set(mask)) < 2:
        continue
    j, tam = 0.0, []
    for g in (0, 1):
        v = diem[[i for i, m in enumerate(mask) if m == g]]
        tam.append(v.mean())
        j += ((v - v.mean()) ** 2).sum()
    if best is None or j < best[0]:
        best = (j, list(mask), tam)
print("toi uu toan cuc: inertia %.2f | tam %s | gan %s"
      % (best[0], [round(t, 2) for t in best[2]], best[1]))

# 2) Lloyd tu khoi tao xau [0, 6]
m = KMeans(n_clusters=2, n_init=1, random_state=0,
           init=np.array([[0.0], [6.0]])).fit(X)
print("khoi tao [0,6]: inertia %.2f | tam %s | gan %s"
      % (m.inertia_, [round(c, 4) for c in m.cluster_centers_.ravel()], m.labels_.tolist()))

# 3) n_init=1 co hay bi ket khong? thu 20 seed
bad = 0
cao = 0.0
for seed in range(20):
    r = KMeans(n_clusters=2, n_init=1, random_state=seed).fit(X)
    cao = max(cao, r.inertia_)
    if r.inertia_ > best[0] + 1e-9:
        bad += 1
print("n_init=1 voi 20 seed: %d/20 lan ket o nghiem khong toi uu (cao nhat %.2f)"
      % (bad, cao))
r10 = [KMeans(n_clusters=2, n_init=10, random_state=s).fit(X).inertia_ for s in range(20)]
print("n_init=10 voi 20 seed: moi lan deu dat %.2f: %s"
      % (r10[0], all(abs(v - best[0]) < 1e-9 for v in r10)))

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

def khach(n=1200, seed=97):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(2.5, n) + 1
    spend = rng.gamma(shape=2.0, scale=90.0, size=n) + 40 * orders
    recency = rng.gamma(shape=2.0, scale=18.0, size=n)
    return np.column_stack([orders, recency, spend]).astype(float)

X = khach()
ten = ["orders", "recency", "spend"]
print("trung binh:", np.round(X.mean(axis=0), 1).tolist(),
      "| do lech chuan:", np.round(X.std(axis=0), 1).tolist())
Z = StandardScaler().fit_transform(X)
print("\n%-3s %10s %11s %14s" % ("k", "inertia", "silhouette", "chenh inertia"))
truoc = None
for k in range(2, 7):
    m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    s = silhouette_score(Z, m.labels_)
    print("%-3d %10.2f %11.4f %14s"
          % (k, m.inertia_, s, "-" if truoc is None else "%+.1f" % (m.inertia_ - truoc)))
    truoc = m.inertia_
print("\nmo ta tung nhom voi k=3 (don vi goc):")
m3 = KMeans(n_clusters=3, n_init=10, random_state=42).fit(Z)
for g in range(3):
    print("  nhom %d: n=%3d | %s" % (g, (m3.labels_ == g).sum(),
          dict(zip(ten, np.round(X[m3.labels_ == g].mean(axis=0), 1)))))

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def khach(n=1200, seed=97):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(2.5, n) + 1
    spend = rng.gamma(shape=2.0, scale=90.0, size=n) + 40 * orders
    recency = rng.gamma(shape=2.0, scale=18.0, size=n)
    return np.column_stack([orders, recency, spend]).astype(float)

X = khach()
A, B = train_test_split(X, test_size=0.5, random_state=42)
sA, sB = StandardScaler().fit(A), StandardScaler().fit(B)
mA = {k: KMeans(n_clusters=k, n_init=10, random_state=42).fit(sA.transform(A))
      for k in (2, 3, 4, 5)}
mB = {k: KMeans(n_clusters=k, n_init=10, random_state=42).fit(sB.transform(B))
      for k in (2, 3, 4, 5)}
print("%-3s %12s %14s %14s" % ("k", "ARI 2 nua", "silhouette A", "silhouette B"))
for k in (2, 3, 4, 5):
    gan_bang_tam_A = mA[k].predict(sB.transform(B))   # dung tam cua nua A
    print("%-3d %12.4f %14.4f %14.4f"
          % (k, adjusted_rand_score(gan_bang_tam_A, mB[k].labels_),
             silhouette_score(sA.transform(A), mA[k].labels_),
             silhouette_score(sB.transform(B), mB[k].labels_)))

print("\nhoan doi nhan giua 2 lan fit cung du lieu, k=3:")
Z = StandardScaler().fit_transform(X)
m1 = KMeans(n_clusters=3, n_init=10, random_state=1).fit(Z)
m2 = KMeans(n_clusters=3, n_init=10, random_state=2).fit(Z)
print("  seed 1 nhan 10 khach dau:", m1.labels_[:10].tolist())
print("  seed 2 nhan 10 khach dau:", m2.labels_[:10].tolist())
print("  ARI giua hai lan: %.4f" % adjusted_rand_score(m1.labels_, m2.labels_))

print("\nanh huong cua scaler (k=3, cung seed):")
mz = KMeans(n_clusters=3, n_init=10, random_state=42).fit(Z)
mr = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
print("  ARI co scaler vs khong scaler: %.4f" % adjusted_rand_score(mz.labels_, mr.labels_))
for nhan, m in (("co scaler", mz), ("khong scaler", mr)):
    print("  %-13s kich thuoc nhom %s" % (nhan, np.bincount(m.labels_).tolist()))
    for g in range(3):
        print("     nhom %d: don %.1f | recency %.1f | spend %.0f"
              % (g, X[m.labels_ == g, 0].mean(), X[m.labels_ == g, 1].mean(),
                 X[m.labels_ == g, 2].mean()))

import timeit
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def khach(n=1200, seed=97):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(2.5, n) + 1
    spend = rng.gamma(shape=2.0, scale=90.0, size=n) + 40 * orders
    recency = rng.gamma(shape=2.0, scale=18.0, size=n)
    return np.column_stack([orders, recency, spend]).astype(float)

Z = StandardScaler().fit_transform(khach())
print("thoi gian fit (n=1200, 3 cot, n_init=10):")
for k in (2, 3, 5, 10):
    t = min(timeit.repeat(lambda: KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z),
                          number=1, repeat=5))
    print("  k=%2d: %6.2f ms" % (k, 1000 * t))
print("\nthoi gian theo n_init (k=3):")
for ni in (1, 10, 50):
    t = min(timeit.repeat(lambda: KMeans(n_clusters=3, n_init=ni, random_state=42).fit(Z),
                          number=1, repeat=5))
    print("  n_init=%2d: %6.2f ms" % (ni, 1000 * t))
print("\nthoi gian theo so hang (k=3, n_init=10):")
for n in (1200, 12000, 120000):
    Xn = StandardScaler().fit_transform(khach(n=n))
    t = min(timeit.repeat(lambda: KMeans(n_clusters=3, n_init=10, random_state=42).fit(Xn),
                          number=1, repeat=3))
    print("  n=%6d: %8.1f ms" % (n, 1000 * t))

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def khach(n=1200, seed=97):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(2.5, n) + 1
    spend = rng.gamma(shape=2.0, scale=90.0, size=n) + 40 * orders
    recency = rng.gamma(shape=2.0, scale=18.0, size=n)
    return np.column_stack([orders, recency, spend]).astype(float)

X = khach()
A, B = train_test_split(X, test_size=0.5, random_state=42)
sA, sB = StandardScaler().fit(A), StandardScaler().fit(B)
print("%-3s %10s %11s %10s %10s %s"
      % ("k", "silhouette", "ARI 2 nua", "nhom nho", "nhom lon", "ket luan"))
for k in range(2, 7):
    mA = KMeans(n_clusters=k, n_init=10, random_state=42).fit(sA.transform(A))
    mB = KMeans(n_clusters=k, n_init=10, random_state=42).fit(sB.transform(B))
    ari = adjusted_rand_score(mA.predict(sB.transform(B)), mB.labels_)
    sil = silhouette_score(sA.transform(A), mA.labels_)
    co = np.bincount(mA.labels_)
    ket = "giu" if (sil > 0.30 and ari > 0.85) else "bo"
    print("%-3d %10.4f %11.4f %10d %10d %s" % (k, sil, ari, co.min(), co.max(), ket))
