# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-chia-theo-khach-hang-va-thoi-gian.md
def chia_theo_nhom(nhom, so_fold):
    """Chia nhom vao fold theo kieu tham lam: nhom lon nhat vao fold dang it hang nhat."""
    dem = {}
    for g in nhom:
        dem[g] = dem.get(g, 0) + 1
    tai = [0] * so_fold
    thuoc = {}
    for g in sorted(dem, key=lambda k: -dem[k]):
        i = min(range(so_fold), key=lambda j: tai[j])
        thuoc[g] = i
        tai[i] += dem[g]
    fold = [thuoc[g] for g in nhom]
    return fold, tai

nhom = ["A", "A", "B", "B", "C", "C", "D", "D", "D", "D"]
fold, tai = chia_theo_nhom(nhom, 3)
print("nhom", nhom)
print("fold", fold)
print("so hang moi fold", tai)
for f in range(3):
    test = [i for i, v in enumerate(fold) if v == f]
    train = [i for i, v in enumerate(fold) if v != f]
    print("fold %d: test nhom %s | train nhom %s"
          % (f, sorted({nhom[i] for i in test}), sorted({nhom[i] for i in train})))

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, TimeSeriesSplit

groups = np.array(["A", "A", "B", "B", "C", "C", "D", "D", "D", "D"])
X = np.arange(len(groups)).reshape(-1, 1)
y = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 0])

print("GroupKFold(3)")
for i, (tr, te) in enumerate(GroupKFold(n_splits=3).split(X, groups=groups), 1):
    print("  fold %d: test %-12s | train %-18s | hang test/train %d/%d"
          % (i, sorted(set(groups[te].tolist())), sorted(set(groups[tr].tolist())),
             len(te), len(tr)))

print("StratifiedGroupKFold(2)")
for i, (tr, te) in enumerate(StratifiedGroupKFold(n_splits=2).split(X, y, groups), 1):
    print("  fold %d: test %-12s | ty le lop test %s"
          % (i, sorted(set(groups[te].tolist())),
             [round(float(y[te].mean()), 2), round(float(1 - y[te].mean()), 2)]))

print("TimeSeriesSplit(3, test_size=2, gap=1) tren 10 thoi diem")
for i, (tr, te) in enumerate(TimeSeriesSplit(n_splits=3, test_size=2, gap=1).split(np.arange(10)), 1):
    print("  fold %d: train %-20s | test %s" % (i, tr.tolist(), te.tolist()))

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

def du_lieu(n_khach=500, moi_khach=4, seed=3):
    """Moi khach co ma ho khau rieng (gan nhu dinh danh) va muc chi tieu rieng."""
    rng = np.random.default_rng(seed)
    muc = rng.normal(500.0, 120.0, n_khach)
    X, y, nhom = [], [], []
    for c in range(n_khach):
        ma_ho = 100000 + c * 7
        for _ in range(moi_khach):
            X.append([muc[c] + rng.normal(0.0, 10.0), ma_ho + rng.normal(0.0, 0.001)])
            y.append(muc[c] + rng.normal(0.0, 20.0))
            nhom.append(c)
    return np.array(X), np.array(y), np.array(nhom)

X, y, nhom = du_lieu()
print("so hang", X.shape[0], "| so khach", len(set(nhom.tolist())))
print("%-22s %10s %12s %10s" % ("mo hinh", "KFold", "GroupKFold", "lac quan"))
for ten, mo in [("LinearRegression", LinearRegression()),
                ("KNeighbors k=1", KNeighborsRegressor(n_neighbors=1)),
                ("DecisionTree", DecisionTreeRegressor(random_state=0))]:
    kf = cross_val_score(mo, X, y, cv=KFold(5, shuffle=True, random_state=0),
                         scoring="neg_mean_absolute_error")
    gk = cross_val_score(mo, X, y, groups=nhom, cv=GroupKFold(5),
                         scoring="neg_mean_absolute_error")
    print("%-22s %10.2f %12.2f %10.2f" % (ten, -kf.mean(), -gk.mean(), -gk.mean() + kf.mean()))

import timeit
import numpy as np
from sklearn.model_selection import GroupKFold, KFold

rng = np.random.default_rng(1)
n, so_khach = 20_000, 2_000
khach = rng.integers(0, so_khach, n)
khach[:6_000] = so_khach          # mot "khach" chiem 6.000 hang (vi du: khach doanh nghiep)
X = np.zeros((n, 1))
print("so hang", n, "| so nhom", len(set(khach.tolist())), "| nhom lon nhat", int(np.bincount(khach).max()))

for ten, cv in [("KFold theo hang", KFold(5, shuffle=True, random_state=0)),
                ("GroupKFold theo khach", GroupKFold(5))]:
    co = khach if "Group" in ten else None
    co_te = [len(te) for _, te in cv.split(X, groups=co)]
    co_tr = [len(tr) for tr, _ in cv.split(X, groups=co)]
    t = min(timeit.repeat(lambda: list(cv.split(X, groups=co)), number=1, repeat=3))
    print("%-22s test %s | lon nhat/nho nhat %.2f | %.1f ms"
          % (ten, co_te, max(co_te) / min(co_te), t * 1e3))

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit, cross_val_score

def du_lieu(n_khach=600, n_thang=12, seed=9):
    """Chi tieu thang truoc va so thang da mua lam dac trung; khach moi khong co lich su."""
    rng = np.random.default_rng(seed)
    thang_vao = rng.integers(0, n_thang, n_khach)
    muc = rng.normal(400.0, 130.0, n_khach)
    hang = []
    for c in range(n_khach):
        truoc = 0.0
        for t in range(thang_vao[c], n_thang):
            so_thang = t - thang_vao[c]
            chi_tieu = muc[c] * (1.0 + 0.06 * so_thang) + rng.normal(0.0, 60.0)
            y = 0.75 * truoc + 0.25 * muc[c] + rng.normal(0.0, 40.0)
            hang.append((t, c, float(so_thang), truoc, y))
            truoc = chi_tieu
    a = np.array(hang)
    return a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2], a[:, 3], a[:, 4]

thang, khach, so_thang, truoc, y = du_lieu()
X = np.column_stack([so_thang, truoc])
print("so hang", len(y), "| so khach", len(set(khach.tolist())),
      "| ty le hang khong co lich su %.3f" % float((truoc == 0).mean()))

mo = Ridge(alpha=1.0)
kf = cross_val_score(mo, X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="neg_mean_absolute_error")
gk = cross_val_score(mo, X, y, groups=khach, cv=GroupKFold(5), scoring="neg_mean_absolute_error")
ts = cross_val_score(mo, X, y, cv=TimeSeriesSplit(n_splits=4, test_size=600), scoring="neg_mean_absolute_error")
print("%-34s MAE %7.2f" % ("KFold theo hang (ro ri khach)", -kf.mean()))
print("%-34s MAE %7.2f" % ("GroupKFold theo khach", -gk.mean()))
print("%-34s MAE %7.2f" % ("TimeSeriesSplit theo thang", -ts.mean()))

sai_moi, sai_cu, so_moi, so_cu = [], [], 0, 0
for t in range(6, 12):
    tr = thang < t
    te = thang == t
    mo = Ridge(alpha=1.0).fit(X[tr], y[tr])
    moi = te & (so_thang == 0)
    if moi.sum():
        sai_moi.append(y[moi] - mo.predict(X[moi])); so_moi += int(moi.sum())
    cu = te & ~moi
    sai_cu.append(y[cu] - mo.predict(X[cu])); so_cu += int(cu.sum())
print("%-34s MAE %7.2f  (%d hang)" % ("chi thang tuong lai: khach moi",
                                      np.abs(np.concatenate(sai_moi)).mean(), so_moi))
print("%-34s MAE %7.2f  (%d hang)" % ("chi thang tuong lai: khach quay lai",
                                      np.abs(np.concatenate(sai_cu)).mean(), so_cu))
