# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-one-hot-encoding-va-nhom-chua-tung-gap.md
KENH = ["phone", "store", "web"]
tu_dien = {k: i for i, k in enumerate(KENH)}
du_lieu = ["store", "phone", "web", "store", "app"]
ma_tran = []
for nhan in du_lieu:
    dong = [0] * len(KENH)
    if nhan in tu_dien:
        dong[tu_dien[nhan]] = 1
    ma_tran.append(dong)
print("tu dien", tu_dien)
print("nhan dau vao", du_lieu)
for nhan, dong in zip(du_lieu, ma_tran):
    print("  %-6s -> %s" % (nhan, dong))
so_cot = len(KENH)
print("so cot", so_cot)
tong_so = len(du_lieu) * so_cot
so_khac_khong = sum(sum(d) for d in ma_tran)
print("so o", tong_so, "so o bang 1", so_khac_khong,
      "ty le khac khong", round(so_khac_khong / tong_so, 4))

import warnings
warnings.simplefilter("ignore", UserWarning)
import numpy as np
from sklearn.preprocessing import OneHotEncoder

X = np.array([["store"], ["phone"], ["web"], ["store"]])
enc = OneHotEncoder(sparse_output=False)
Z = enc.fit_transform(X)
print("categories_", enc.categories_[0].tolist())
print("ten cot", enc.get_feature_names_out(["kênh"]).tolist())
print("ma tran\n", Z.astype(int))
print("dang", Z.shape)

moi = np.array([["app"]])
try:
    enc.transform(moi)
except ValueError as e:
    print("error ->", type(e).__name__, str(e)[:60])
bo_qua = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(X)
print("ignore ->", bo_qua.transform(moi).astype(int).tolist())
with warnings.catch_warnings(record=True) as bat:
    warnings.simplefilter("always")
    canh_bao = OneHotEncoder(sparse_output=False, handle_unknown="warn").fit(X)
    ra = canh_bao.transform(moi)
print("warn ->", ra.astype(int).tolist(), "| so canh bao", len(bat))

import warnings
warnings.simplefilter("ignore", UserWarning)
import numpy as np
from sklearn.preprocessing import OneHotEncoder

X = np.array([["store"], ["phone"], ["web"], ["store"]])
rong = OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore").fit(X)
print("categories_", rong.categories_[0].tolist())
print("drop_idx_", rong.drop_idx_)
print("ten cot", rong.get_feature_names_out(["kênh"]).tolist())
print("ma tran\n", rong.transform(X).astype(int))
print("phone", rong.transform([["phone"]]).astype(int).tolist(),
      "web", rong.transform([["web"]]).astype(int).tolist(),
      "app", rong.transform([["app"]]).astype(int).tolist())

import timeit
import numpy as np
from sklearn.preprocessing import OneHotEncoder

rng = np.random.default_rng(1)
n, so_nhan = 100_000, 50
nhan = np.array(["k%02d" % i for i in range(so_nhan)])
X = rng.choice(nhan, n).reshape(-1, 1)
for ten, thua in [("thua (mac dinh)", True), ("dac", False)]:
    enc = OneHotEncoder(sparse_output=thua)
    t = min(timeit.repeat(lambda: enc.fit_transform(X), number=1, repeat=3))
    Z = enc.fit_transform(X)
    if thua:
        byte = Z.data.nbytes + Z.indices.nbytes + Z.indptr.nbytes
    else:
        byte = Z.nbytes
    print(ten, "dang", Z.shape, "MB", round(byte / 1e6, 1),
          "fit_transform", round(t * 1e3, 1), "ms")
print("so o", n * so_nhan, "so o bang 1", n)

import warnings
warnings.simplefilter("ignore", UserWarning)
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

def du_lieu(n=1500, seed=4):
    rng = np.random.default_rng(seed)
    pho_bien = np.array(["store", "phone", "web", "zalo"])
    hiem = np.array(["kenh_%02d" % i for i in range(40)])
    chon = rng.random(n)
    kenh = np.where(chon < 0.70, rng.choice(pho_bien, n), rng.choice(hiem, n))
    hieu_ung = {"store": -1.1, "phone": 1.1, "web": 0.35, "zalo": -0.15}
    logit = np.array([hieu_ung.get(k, 0.1) for k in kenh]) - 0.4
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return kenh.reshape(-1, 1), y

X, y = du_lieu()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
print("so dong", X.shape[0], "so nhan khac nhau", len(np.unique(X)))
dem = {k: int((X.ravel() == k).sum()) for k in np.unique(X)}
print("5 nhan hiem nhat co so dong", sorted(v for v in dem.values())[:5])
for ten, enc in [("tat ca nhan", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
                 ("min_frequency=20", OneHotEncoder(sparse_output=False, min_frequency=20,
                                                    handle_unknown="infrequent_if_exist"))]:
    pipe = make_pipeline(enc, LogisticRegression(max_iter=2000))
    diem = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    rong = pipe.fit(X, y).named_steps["onehotencoder"].get_feature_names_out(["kênh"]).size
    print(ten, "so cot", rong, "AUC", round(diem.mean(), 4), "+-", round(diem.std(), 4))
for ten, enc in [("ignore", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
                 ("infrequent_if_exist", OneHotEncoder(sparse_output=False, min_frequency=20,
                                                       handle_unknown="infrequent_if_exist"))]:
    pipe = make_pipeline(enc, LogisticRegression(max_iter=2000)).fit(X, y)
    print(ten, "xac suat kenh moi", round(float(pipe.predict_proba([["app"]])[0, 1]), 4))
pipe = make_pipeline(OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
                     LogisticRegression(max_iter=2000)).fit(X, y)
for k in ["phone", "store", "app"]:
    print("  kenh", k, round(float(pipe.predict_proba([[k]])[0, 1]), 4))

import warnings
warnings.simplefilter("ignore", UserWarning)
import numpy as np
from sklearn.preprocessing import OneHotEncoder

nhieu = np.array([["phone"]] * 30 + [["store"]] * 12 + [["web"]] * 3 + [["zalo"]] * 2
                 + [["app"]] * 2 + [["khac"]] * 1)
gop = OneHotEncoder(sparse_output=False, min_frequency=5,
                    handle_unknown="infrequent_if_exist").fit(nhieu)
print("categories_", gop.categories_[0].tolist())
print("nhom hiem", gop.infrequent_categories_[0].tolist())
print("ten cot", gop.get_feature_names_out(["kênh"]).tolist())
print("khac ->", gop.transform([["khac"]]).astype(int).tolist())
print("app ->", gop.transform([["app"]]).astype(int).tolist())
