# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-du-an-phan-loai-phan-hoi-va-audit-loi.md
import unicodedata
from collections import Counter

def norm(t):
    return " ".join(unicodedata.normalize("NFC", t).lower().split())

dòng = ["Giao  hàng nhanh ", "giao hàng nhanh", "Giao hàng NHANH",
        "đóng gói rách nát", "Đóng gói rách nát ", "nhân viên khó chịu",
        "nhân viên vui vẻ", "giá đắt quá", "giá tốt", "sản phẩm lỗi"]
nhom = Counter(norm(t) for t in dòng)
print("dòng %d | nội dung độc nhất %d | tỉ lệ dòng dư %.4f"
      % (len(dòng), len(nhom), 1 - len(nhom) / len(dòng)))
for k, v in nhom.items():
    if v > 1:
        print("  x%d  %r" % (v, k))

# precision / recall / F1 bằng tay, lớp "khen" = 1
thật = [0, 0, 1, 1, 1, 0, 1, 0]
đoán = [0, 1, 1, 0, 1, 1, 1, 0]
tp = sum(1 for a, b in zip(thật, đoán) if a == 1 and b == 1)
fp = sum(1 for a, b in zip(thật, đoán) if a == 0 and b == 1)
fn = sum(1 for a, b in zip(thật, đoán) if a == 1 and b == 0)
P, R = tp / (tp + fp), tp / (tp + fn)
print("\nTP %d FP %d FN %d -> P %.4f | R %.4f | F1 %.4f"
      % (tp, fp, fn, P, R, 2 * P * R / (P + R)))

# trần do nhãn sai
for eps in (0.02, 0.06, 0.12):
    print("  nhãn sai %.0f%% -> trần accuracy xấp xỉ %.4f" % (100 * eps, 1 - eps))

import unicodedata
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

def norm(t):
    return " ".join(unicodedata.normalize("NFC", t).lower().split())

CHU_DE = [
    ("giao hang", ["giao hang nhanh", "ship cang nhanh", "giao dung hen"],
                  ["giao hang tre 3 ngay", "ship cham kinh khung", "khong giao dung hen"],
                  ["giao hang khong nhanh nhu hua", "chua giao dung hen"]),
    ("dong goi", ["dong goi can than", "hop chac chan", "boc ky"],
                  ["dong goi rach nat", "hop bi mop", "boc so sai"],
                  ["dong goi khong duoc can than"]),
    ("nhan vien", ["nhan vien vui ve", "tu van nhiet tinh", "nhan vien de thuong"],
                  ["nhan vien kho chiu", "thai do te", "nhan vien lanh nhat"],
                  ["nhan vien khong duoc vui ve", "chua thay nhiet tinh"]),
    ("san pham", ["san pham dep", "may chay em", "hang xin"],
                  ["san pham loi", "may keu to", "hang loi ngay tu dau"],
                  ["san pham khong dep nhu hinh", "chua dung duoc da hong"]),
    ("gia", ["gia tot", "gia hop ly", "re hon cho khac"],
                  ["gia dat qua", "gia cao hon cho khac", "qua mac"],
                  ["gia khong he tot", "chua thay hop ly"]),
    ("bao hanh", ["bao hanh nhanh gon", "duoc doi moi ngay", "bao hanh tan noi"],
                  ["bao hanh cham", "bi tu choi bao hanh", "cho 3 tuan chua xong"],
                  ["bao hanh khong nhanh", "chua duoc bao hanh"]),
]
KQ = {1: ["rat hai long", "se quay lai", "mua rat vui", "rat ok"],
      0: ["rat that vong", "khong bao gio quay lai", "mua rat buc", "hoi hau"]}
DUOI = ["", " lan 2", " thang truoc", " o quan 7", " don 12345", " lan dau mua"]

def tao(n=300, seed=5, ty_le_trung=0.15, ty_le_nhieu_y=0.15, ty_le_nhan_nhieu=0.06):
    rng = np.random.default_rng(seed)
    rows, ys, loai = [], [], []
    for _ in range(n):
        cd, khen, che, che_pd = CHU_DE[rng.integers(len(CHU_DE))]
        r = rng.random()
        if r < ty_le_nhieu_y:
            t = "%s nhung %s, %s" % (khen[rng.integers(3)], che[rng.integers(3)],
                                     KQ[0][rng.integers(4)]); y, l = 0, "nhieu-y"
        elif r < ty_le_nhieu_y + 0.20:
            t = "%s, %s" % (che_pd[rng.integers(len(che_pd))], KQ[0][rng.integers(4)]); y, l = 0, "phu-dinh"
        elif r < ty_le_nhieu_y + 0.35:
            t = "mua rat buc, %s" % khen[rng.integers(3)]; y, l = 1, "tu-trai-nghia"
        elif r < 0.78:
            t = "%s, %s" % (khen[rng.integers(3)], KQ[1][rng.integers(4)]); y, l = 1, "khen"
        else:
            t = "%s, %s" % (che[rng.integers(3)], KQ[0][rng.integers(4)]); y, l = 0, "che"
        t = (t + DUOI[rng.integers(len(DUOI))]).strip()
        rows.append(t); ys.append(y); loai.append(l)
    y = np.array(ys); loai = np.array(loai)
    if ty_le_nhan_nhieu > 0:
        flip = rng.random(n) < ty_le_nhan_nhieu
        y = np.where(flip, 1 - y, y); loai = np.where(flip, "nhan-nhieu", loai)
    if ty_le_trung > 0:
        k = int(ty_le_trung * n); chon = rng.choice(n, k, replace=False)
        rows = rows + [rows[i] for i in chon]; y = np.r_[y, y[chon]]; loai = np.r_[loai, loai[chon]]
    return rows, y, loai

texts, y, loai = tao()
groups = np.array([norm(t) for t in texts])
_, first = np.unique(groups, return_index=True)
print("dòng %d | nội dung độc nhất %d | tỉ lệ dòng dư %.4f | lớp 1 chiếm %.4f"
      % (len(texts), len(first), 1 - len(first) / len(texts), y.mean()))

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(cv.split(texts, y, groups))
for tr, te in splits:
    assert not set(groups[tr]) & set(groups[te])

pipe = make_pipeline(TfidfVectorizer(preprocessor=norm, analyzer="char_wb",
                                    ngram_range=(3, 5)),
                     LinearSVC(C=1, random_state=42))
pred = cross_val_predict(pipe, texts, y, cv=splits, n_jobs=1)
print("trên dòng        : acc %.4f | macro F1 %.4f"
      % (accuracy_score(y, pred), f1_score(y, pred, average="macro")))
print("trên nội dung độc nhất: acc %.4f | macro F1 %.4f"
      % (accuracy_score(y[first], pred[first]), f1_score(y[first], pred[first], average="macro")))

import unicodedata
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

def norm(t):
    return " ".join(unicodedata.normalize("NFC", t).lower().split())

CHU_DE = [
    ("giao hang", ["giao hang nhanh", "ship cang nhanh", "giao dung hen"],
                  ["giao hang tre 3 ngay", "ship cham kinh khung", "khong giao dung hen"],
                  ["giao hang khong nhanh nhu hua", "chua giao dung hen"]),
    ("dong goi", ["dong goi can than", "hop chac chan", "boc ky"],
                  ["dong goi rach nat", "hop bi mop", "boc so sai"],
                  ["dong goi khong duoc can than"]),
    ("nhan vien", ["nhan vien vui ve", "tu van nhiet tinh", "nhan vien de thuong"],
                  ["nhan vien kho chiu", "thai do te", "nhan vien lanh nhat"],
                  ["nhan vien khong duoc vui ve", "chua thay nhiet tinh"]),
    ("san pham", ["san pham dep", "may chay em", "hang xin"],
                  ["san pham loi", "may keu to", "hang loi ngay tu dau"],
                  ["san pham khong dep nhu hinh", "chua dung duoc da hong"]),
    ("gia", ["gia tot", "gia hop ly", "re hon cho khac"],
                  ["gia dat qua", "gia cao hon cho khac", "qua mac"],
                  ["gia khong he tot", "chua thay hop ly"]),
    ("bao hanh", ["bao hanh nhanh gon", "duoc doi moi ngay", "bao hanh tan noi"],
                  ["bao hanh cham", "bi tu choi bao hanh", "cho 3 tuan chua xong"],
                  ["bao hanh khong nhanh", "chua duoc bao hanh"]),
]
KQ = {1: ["rat hai long", "se quay lai", "mua rat vui", "rat ok"],
      0: ["rat that vong", "khong bao gio quay lai", "mua rat buc", "hoi hau"]}
DUOI = ["", " lan 2", " thang truoc", " o quan 7", " don 12345", " lan dau mua"]

def tao(n=300, seed=5, ty_le_trung=0.15, ty_le_nhieu_y=0.15, ty_le_nhan_nhieu=0.06):
    rng = np.random.default_rng(seed)
    rows, ys, loai = [], [], []
    for _ in range(n):
        cd, khen, che, che_pd = CHU_DE[rng.integers(len(CHU_DE))]
        r = rng.random()
        if r < ty_le_nhieu_y:
            t = "%s nhung %s, %s" % (khen[rng.integers(3)], che[rng.integers(3)],
                                     KQ[0][rng.integers(4)]); y, l = 0, "nhieu-y"
        elif r < ty_le_nhieu_y + 0.20:
            t = "%s, %s" % (che_pd[rng.integers(len(che_pd))], KQ[0][rng.integers(4)]); y, l = 0, "phu-dinh"
        elif r < ty_le_nhieu_y + 0.35:
            t = "mua rat buc, %s" % khen[rng.integers(3)]; y, l = 1, "tu-trai-nghia"
        elif r < 0.78:
            t = "%s, %s" % (khen[rng.integers(3)], KQ[1][rng.integers(4)]); y, l = 1, "khen"
        else:
            t = "%s, %s" % (che[rng.integers(3)], KQ[0][rng.integers(4)]); y, l = 0, "che"
        t = (t + DUOI[rng.integers(len(DUOI))]).strip()
        rows.append(t); ys.append(y); loai.append(l)
    y = np.array(ys); loai = np.array(loai)
    if ty_le_nhan_nhieu > 0:
        flip = rng.random(n) < ty_le_nhan_nhieu
        y = np.where(flip, 1 - y, y); loai = np.where(flip, "nhan-nhieu", loai)
    if ty_le_trung > 0:
        k = int(ty_le_trung * n); chon = rng.choice(n, k, replace=False)
        rows = rows + [rows[i] for i in chon]; y = np.r_[y, y[chon]]; loai = np.r_[loai, loai[chon]]
    return rows, y, loai

texts, y, loai = tao()
groups = np.array([norm(t) for t in texts])

def pipe():
    return make_pipeline(TfidfVectorizer(preprocessor=norm, analyzer="char_wb",
                                        ngram_range=(3, 5)),
                         LinearSVC(C=1, random_state=42))

cv_rand = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
co_ban_sao = np.zeros(len(texts), bool)
for tr, te in cv_rand.split(texts, y):
    gt = set(groups[tr])
    co_ban_sao[te] = [g in gt for g in groups[te]]
p_rand = cross_val_predict(pipe(), texts, y, cv=cv_rand, n_jobs=1)
print("A) StratifiedKFold      : acc %.4f | macro F1 %.4f"
      % (accuracy_score(y, p_rand), f1_score(y, p_rand, average="macro")))
print("   hàng CÓ bản sao trong train: n=%d (%.1f%%) acc %.4f"
      % (co_ban_sao.sum(), 100 * co_ban_sao.mean(), accuracy_score(y[co_ban_sao], p_rand[co_ban_sao])))
print("   hàng KHÔNG có bản sao      : n=%d (%.1f%%) acc %.4f"
      % ((~co_ban_sao).sum(), 100 * (~co_ban_sao).mean(),
         accuracy_score(y[~co_ban_sao], p_rand[~co_ban_sao])))

cv_grp = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(cv_grp.split(texts, y, groups))
p_grp = cross_val_predict(pipe(), texts, y, cv=splits, n_jobs=1)
print("B) StratifiedGroupKFold : acc %.4f" % accuracy_score(y, p_grp))
print("   chênh lệch A - B      : %+.4f" % (accuracy_score(y, p_rand) - accuracy_score(y, p_grp)))

import unicodedata
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

CHU_DE = [
    ("giao hang", ["giao hang nhanh", "ship cang nhanh", "giao dung hen"],
                  ["giao hang tre 3 ngay", "ship cham kinh khung", "khong giao dung hen"],
                  ["giao hang khong nhanh nhu hua", "chua giao dung hen"]),
    ("dong goi", ["dong goi can than", "hop chac chan", "boc ky"],
                  ["dong goi rach nat", "hop bi mop", "boc so sai"],
                  ["dong goi khong duoc can than"]),
    ("nhan vien", ["nhan vien vui ve", "tu van nhiet tinh", "nhan vien de thuong"],
                  ["nhan vien kho chiu", "thai do te", "nhan vien lanh nhat"],
                  ["nhan vien khong duoc vui ve", "chua thay nhiet tinh"]),
    ("san pham", ["san pham dep", "may chay em", "hang xin"],
                  ["san pham loi", "may keu to", "hang loi ngay tu dau"],
                  ["san pham khong dep nhu hinh", "chua dung duoc da hong"]),
    ("gia", ["gia tot", "gia hop ly", "re hon cho khac"],
                  ["gia dat qua", "gia cao hon cho khac", "qua mac"],
                  ["gia khong he tot", "chua thay hop ly"]),
    ("bao hanh", ["bao hanh nhanh gon", "duoc doi moi ngay", "bao hanh tan noi"],
                  ["bao hanh cham", "bi tu choi bao hanh", "cho 3 tuan chua xong"],
                  ["bao hanh khong nhanh", "chua duoc bao hanh"]),
]
KQ = {1: ["rat hai long", "se quay lai", "mua rat vui", "rat ok"],
      0: ["rat that vong", "khong bao gio quay lai", "mua rat buc", "hoi hau"]}
DUOI = ["", " lan 2", " thang truoc", " o quan 7", " don 12345", " lan dau mua"]

def tao(n=300, seed=5, ty_le_trung=0.15, ty_le_nhieu_y=0.15, ty_le_nhan_nhieu=0.06):
    rng = np.random.default_rng(seed)
    rows, ys, loai = [], [], []
    for _ in range(n):
        cd, khen, che, che_pd = CHU_DE[rng.integers(len(CHU_DE))]
        r = rng.random()
        if r < ty_le_nhieu_y:
            t = "%s nhung %s, %s" % (khen[rng.integers(3)], che[rng.integers(3)],
                                     KQ[0][rng.integers(4)]); y, l = 0, "nhieu-y"
        elif r < ty_le_nhieu_y + 0.20:
            t = "%s, %s" % (che_pd[rng.integers(len(che_pd))], KQ[0][rng.integers(4)]); y, l = 0, "phu-dinh"
        elif r < ty_le_nhieu_y + 0.35:
            t = "mua rat buc, %s" % khen[rng.integers(3)]; y, l = 1, "tu-trai-nghia"
        elif r < 0.78:
            t = "%s, %s" % (khen[rng.integers(3)], KQ[1][rng.integers(4)]); y, l = 1, "khen"
        else:
            t = "%s, %s" % (che[rng.integers(3)], KQ[0][rng.integers(4)]); y, l = 0, "che"
        t = (t + DUOI[rng.integers(len(DUOI))]).strip()
        rows.append(t); ys.append(y); loai.append(l)
    y = np.array(ys); loai = np.array(loai)
    if ty_le_nhan_nhieu > 0:
        flip = rng.random(n) < ty_le_nhan_nhieu
        y = np.where(flip, 1 - y, y); loai = np.where(flip, "nhan-nhieu", loai)
    if ty_le_trung > 0:
        k = int(ty_le_trung * n); chon = rng.choice(n, k, replace=False)
        rows = rows + [rows[i] for i in chon]; y = np.r_[y, y[chon]]; loai = np.r_[loai, loai[chon]]
    return rows, y, loai

def norm(t):
    return " ".join(unicodedata.normalize("NFC", t).lower().split())

texts, y, loai = tao()
groups = np.array([norm(t) for t in texts])
_, first = np.unique(groups, return_index=True)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(cv.split(texts, y, groups))
pipe = make_pipeline(TfidfVectorizer(preprocessor=norm, analyzer="char_wb",
                                    ngram_range=(3, 5)),
                     LinearSVC(C=1, random_state=42))
pred = cross_val_predict(pipe, texts, y, cv=splits, n_jobs=1)

lo = loai[first]; pr = pred[first]; that = y[first]; sai = pr != that
print("audit %d nội dung độc nhất: %d lỗi | acc %.4f"
      % (len(first), sai.sum(), accuracy_score(that, pr)))
for ten in ["khen", "che", "phu-dinh", "nhieu-y", "tu-trai-nghia", "nhan-nhieu"]:
    m = lo == ten
    if m.sum():
        print("  %-14s n=%4d | acc %.4f | sai %3d"
              % (ten, m.sum(), accuracy_score(that[m], pr[m]), sai[m].sum()))
print("\n10 lỗi đầu tiên:")
for i in np.where(sai)[0][:10]:
    print("  %-58r thật %d đoán %d [%s]" % (texts[first[i]], that[i], pr[i], lo[i]))
sach = lo != "nhan-nhieu"
print("\nbỏ %d hàng bị gán nhãn sai -> acc %.4f (trên %d hàng)"
      % ((~sach).sum(), accuracy_score(that[sach], pr[sach]), sach.sum()))
