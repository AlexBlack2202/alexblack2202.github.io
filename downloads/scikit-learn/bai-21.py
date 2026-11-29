# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-naive-bayes-va-dem-tu.md
import math

dem = {1: {"nhanh": 3, "tot": 3, "giao": 1, "cham": 1},
       0: {"nhanh": 1, "tot": 0, "giao": 3, "cham": 4}}
so_cau = {1: 4, 0: 4}
V = 4
alpha = 1.0

print("%-6s %8s %14s %14s" % ("tu", "dem(1)", "p khong tron", "p lam tron"))
for w in dem[1]:
    p0 = dem[1][w] / sum(dem[1].values())
    p1 = (dem[1][w] + alpha) / (sum(dem[1].values()) + alpha * V)
    print("%-6s %8d %14.4f %14.4f" % (w, dem[1][w], p0, p1))
print("ti so kha nang 'nhanh':", round(((3 + alpha) / 12) / ((1 + alpha) / 12), 4))

def diem(cau, c, lam_tron):
    """Diem log cua mot cau cho lop c - chi tiet tu trai sang phai."""
    tong = sum(dem[c].values())
    diem_so = math.log(so_cau[c] / sum(so_cau.values()))
    for w in cau:
        k = dem[c].get(w, 0)
        if lam_tron:
            p = (k + alpha) / (tong + alpha * V)
        else:
            p = k / tong if tong else 0.0
        diem_so += math.log(p) if p > 0 else float("-inf")
    return diem_so

cau = ["nhanh", "tot"]
for lam_tron in (False, True):
    s1, s0 = diem(cau, 1, lam_tron), diem(cau, 0, lam_tron)
    print("lam tron %-5s | diem lop 1 %8.4f | diem lop 0 %8s | chon %s"
          % (lam_tron, s1, "-inf" if s0 == float("-inf") else "%.4f" % s0,
             1 if s1 > s0 else 0))

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

def phan_hoi(n=400, seed=21):
    """Phan hoi ngan: lop 1 hai long, lop 0 khong hai long, co cum trung tinh o ca hai."""
    rng = np.random.default_rng(seed)
    tot = ["giao nhanh", "đóng gói tốt", "nhân viên dễ thương", "hàng chính hãng",
           "giá tốt", "sẽ mua lại", "tư vấn nhiệt tình", "giao đúng hẹn"]
    xau = ["giao chậm", "đóng gói sơ sài", "nhân viên khó chịu", "hàng lỗi",
           "giá cao", "không mua lại", "tư vấn qua loa", "giao trễ hẹn",
           "không nhanh", "không tốt"]
    chung = ["mình mua ở đây", "lần đầu mua", "cửa hàng đông", "nhân viên tên Lan",
             "sản phẩm samsung", "đợt khuyến mãi này", "mình ở quận 7"]
    texts, y = [], []
    for _ in range(n):
        c = int(rng.random() < 0.5)
        rieng = tot if c == 1 else xau
        manh = [rieng[i] for i in rng.choice(len(rieng),
                                             size=int(rng.integers(1, 3)), replace=False)]
        manh += [chung[i] for i in rng.choice(len(chung),
                                              size=int(rng.integers(1, 3)), replace=False)]
        rng.shuffle(manh)
        texts.append(". ".join(manh))
        y.append(c)
    return texts, np.array(y)

texts, y = phan_hoi()
print("so phan hoi", len(texts), "| ty le lop 1 %.2f" % float(y.mean()))
print("vi du:", texts[0], "| nhan", int(y[0]))

Xtr, Xte, ytr, yte = train_test_split(texts, y, test_size=0.25, stratify=y, random_state=42)
pipe = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0)).fit(Xtr, ytr)
du = pipe.predict(Xte)
print("so tu vung", len(pipe[0].vocabulary_))
print("accuracy %.4f | f1 lop 0 %.4f" % (accuracy_score(yte, du),
                                          f1_score(yte, du, pos_label=0)))
vec, nb = pipe[0], pipe[1]
ten = np.array(vec.get_feature_names_out())
khac = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
print("tu nghieng lop 1:", [ten[i] for i in np.argsort(-khac)[:5]])
print("tu nghieng lop 0:", [ten[i] for i in np.argsort(khac)[:5]])
print("du doan cau moi:", pipe.predict(["giao nhanh đóng gói tốt",
                                        "giao chậm hàng lỗi"]).tolist())
print("cau phu dinh 'không nhanh':", pipe.predict(["không nhanh"]).tolist())

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

def phan_hoi(n=300, seed=41):
    """Moi phan hoi kem mot ma don hang rieng (gan nhu dinh danh) nhu du lieu that."""
    rng = np.random.default_rng(seed)
    tot = ["giao nhanh", "đóng gói tốt", "nhân viên dễ thương", "hàng chính hãng",
           "giá tốt", "sẽ mua lại"]
    xau = ["giao chậm", "đóng gói sơ sài", "nhân viên khó chịu", "hàng lỗi",
           "giá cao", "không mua lại"]
    texts, y = [], []
    for i in range(n):
        c = int(rng.random() < 0.5)
        nguon = tot if c == 1 else xau
        manh = [nguon[j] for j in rng.choice(len(nguon), size=2, replace=False)]
        manh.append("mã đơn đh%05d" % i)
        texts.append(". ".join(manh))
        y.append(c)
    return texts, np.array(y)

texts, y = phan_hoi()
Xtr, Xte, ytr, yte = train_test_split(texts, y, test_size=0.3, stratify=y, random_state=42)
print("huan luyen %d | test %d" % (len(Xtr), len(Xte)))
vec_all = CountVectorizer().fit(texts)
vec_tr = CountVectorizer().fit(Xtr)
print("tu vung fit tren toan bo %d | fit tren train %d | chenh %d"
      % (len(vec_all.vocabulary_), len(vec_tr.vocabulary_),
         len(vec_all.vocabulary_) - len(vec_tr.vocabulary_)))

nb = MultinomialNB(alpha=1.0).fit([[1, 0, 2], [0, 3, 1]], [1, 0])
print("tong xac suat tu trong moi lop:",
      np.round(np.exp(nb.feature_log_prob_).sum(axis=1), 6).tolist())
print("log prior:", np.round(nb.class_log_prior_, 4).tolist())
try:
    MultinomialNB().fit([[-1.0, 2.0], [1.0, 1.0]], [1, 0])
except ValueError as e:
    print("dau vao am ->", str(e).split("\n")[0][:120])

def du_lieu(n, seed, tu_hiem=25):
    """It cau, tu vung rong: moi cau co them vai tu chi xuat hien mot lan."""
    rng = np.random.default_rng(seed)
    tot = ["giao nhanh", "đóng gói tốt", "giá tốt"]
    xau = ["giao chậm", "đóng gói sơ sài", "giá cao"]
    hiem = ["sp%d" % i for i in range(tu_hiem)]
    texts, y = [], []
    for _ in range(n):
        c = int(rng.random() < 0.5)
        manh = [(tot if c == 1 else xau)[int(rng.integers(0, 3))]]
        manh += list(rng.choice(hiem, size=3, replace=False))
        texts.append(". ".join(manh))
        y.append(c)
    return texts, np.array(y)

Xtr2, ytr2 = du_lieu(60, 51)
Xte2, yte2 = du_lieu(200, 52)
print("it du lieu: huan luyen %d cau, tu vung %d"
      % (len(Xtr2), len(CountVectorizer().fit(Xtr2).vocabulary_)))
print("%-8s %10s" % ("alpha", "accuracy"))
for a in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
    p = make_pipeline(CountVectorizer(), MultinomialNB(alpha=a)).fit(Xtr2, ytr2)
    print("%-8g %10.4f" % (a, accuracy_score(yte2, p.predict(Xte2))))

import timeit
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

def phan_hoi(n=400, seed=21):
    rng = np.random.default_rng(seed)
    tot = ["giao nhanh", "đóng gói tốt", "nhân viên dễ thương", "hàng chính hãng",
           "giá tốt", "sẽ mua lại", "tư vấn nhiệt tình", "giao đúng hẹn"]
    xau = ["giao chậm", "đóng gói sơ sài", "nhân viên khó chịu", "hàng lỗi",
           "giá cao", "không mua lại", "tư vấn qua loa", "giao trễ hẹn",
           "không nhanh", "không tốt"]
    chung = ["mình mua ở đây", "lần đầu mua", "cửa hàng đông", "nhân viên tên Lan",
             "sản phẩm samsung", "đợt khuyến mãi này", "mình ở quận 7"]
    texts, y = [], []
    for _ in range(n):
        c = int(rng.random() < 0.5)
        rieng = tot if c == 1 else xau
        manh = [rieng[i] for i in rng.choice(len(rieng),
                                             size=int(rng.integers(1, 3)), replace=False)]
        manh += [chung[i] for i in rng.choice(len(chung),
                                              size=int(rng.integers(1, 3)), replace=False)]
        rng.shuffle(manh)
        texts.append(". ".join(manh))
        y.append(c)
    return texts, np.array(y)

texts, y = phan_hoi()
Xtr, Xte, ytr, yte = train_test_split(texts, y, test_size=0.25, stratify=y, random_state=42)
print("%-22s %10s %10s %10s" % ("cach bieu dien", "so dac trung", "accuracy", "fit (ms)"))
for ten, vec in [
    ("tu roi (1,1)", CountVectorizer(ngram_range=(1, 1))),
    ("tu + cap 2 (1,2)", CountVectorizer(ngram_range=(1, 2))),
    ("ky tu 3-5 (char_wb)", CountVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
]:
    t = min(timeit.repeat(lambda: make_pipeline(vec, MultinomialNB()).fit(Xtr, ytr),
                          number=1, repeat=3))
    pipe = make_pipeline(vec, MultinomialNB()).fit(Xtr, ytr)
    print("%-22s %10d %10.4f %10.1f"
          % (ten, len(pipe[0].vocabulary_), accuracy_score(yte, pipe.predict(Xte)), t * 1e3))

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

def huan_luyen(n=400, seed=31):
    """Tu 'khong' xuat hien o CA HAI lop: lop 1 hay noi 'khong sao', lop 0 noi 'khong tot'."""
    rng = np.random.default_rng(seed)
    tot = ["hàng tốt", "đóng gói tốt", "không sao", "không cần đổi",
           "nhân viên vui vẻ", "giá tốt"]
    xau = ["hàng lỗi", "đóng gói sơ sài", "không tốt", "không đáng tiền",
           "nhân viên khó chịu", "giá cao"]
    texts, y = [], []
    for _ in range(n):
        c = int(rng.random() < 0.5)
        nguon = tot if c == 1 else xau
        manh = [nguon[i] for i in rng.choice(len(nguon), size=2, replace=False)]
        texts.append(". ".join(manh))
        y.append(c)
    return texts, np.array(y)

def kiem_tra(n=60):
    """Tap kiem tra lop 0: cau phu dinh co tu tich cuc manh ('tot', 'dang tien')."""
    cau = ["không tốt. mình mua hôm qua", "không tốt. lần đầu mua",
           "không đáng tiền. cửa hàng đông"]
    return [cau[i % len(cau)] for i in range(n)], np.zeros(n, dtype=int)

Xtr, ytr = huan_luyen()
Xte, yte = kiem_tra()
print("huan luyen %d cau | kiem tra %d cau lop 0 deu mang y phu dinh"
      % (len(Xtr), len(Xte)))
print("%-20s %10s %10s %14s" % ("cach bieu dien", "so dac trung", "accuracy", "so cau doan lop 1"))
for ten, vec in [("unigram (1,1)", CountVectorizer(ngram_range=(1, 1))),
                 ("them bigram", CountVectorizer(ngram_range=(1, 2)))]:
    pipe = make_pipeline(vec, MultinomialNB(alpha=1.0)).fit(Xtr, ytr)
    du = pipe.predict(Xte)
    print("%-20s %10d %10.4f %14d"
          % (ten, len(pipe[0].vocabulary_), accuracy_score(yte, du), int(du.sum())))
