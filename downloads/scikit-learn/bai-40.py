# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-tfidf-va-pipeline-phan-loai-van-ban.md
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

cau = ["giao nhanh", "giao tốt", "giao đẹp", "giao rách"]
n = len(cau)
tu = sorted({w for c in cau for w in c.split()})
print("n =", n, "| tu vung:", tu)

# tf: dem lan xuat hien; df: so TAI LIEU chua tu
tf = {c: {w: c.split().count(w) for w in tu} for c in cau}
df = {w: sum(1 for c in cau if w in c.split()) for w in tu}
idf_tay = {w: np.log((1 + n) / (1 + df[w])) + 1 for w in tu}
print("df:", df)
print("idf tinh tay:", {w: round(float(v), 4) for w, v in idf_tay.items()})

# vector chuan hoa L2 cua cau "giao rach"
c = "giao rách"
tho = np.array([tf[c][w] * idf_tay[w] for w in tu])
print("tf-idf tho cua '%s':" % c, np.round(tho, 4).tolist())
print("chuan hoa L2:", np.round(tho / np.linalg.norm(tho), 4).tolist())

vec = TfidfVectorizer().fit(cau)
print("\nthu vien: thu tu dac trung", list(vec.get_feature_names_out()))
print("thu vien: idf", np.round(vec.idf_, 4).tolist())
print("thu vien: vector cua '%s'" % c, np.round(vec.transform([c]).toarray()[0], 4).tolist())

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score

CHUNG = ["lần này", "cửa hàng", "mình", "rất", "hơi", "khá", "không", "và", "nhưng", "thì",
         "hàng", "đơn", "mua", "lần đầu", "hôm qua", "ở đây", "giúp", "với", "cũng", "được"]
MAU = {
    "giao-hang": ["giao hàng", "vận chuyển", "shipper", "đóng gói", "kiện hàng",
                  "nhanh", "chậm", "trễ hẹn", "đúng giờ", "phí ship", "giao"],
    "chat-luong": ["sản phẩm", "chất lượng", "bị lỗi", "trầy xước", "rách",
                   "hỏng", "pin", "màn hình", "bền", "hàng"],
    "thai-do": ["nhân viên", "tư vấn", "thái độ", "nhiệt tình", "khó chịu",
                "chu đáo", "lễ phép", "hỗ trợ", "trả lời", "phục vụ"],
}

def corpus(n=600, seed=5, nhieu_nhan=0.08, do_kho=0.45):
    rng = np.random.default_rng(seed)
    lop = list(MAU)
    texts, y = [], []
    for i in range(n):
        k = lop[i % 3]
        rieng = list(rng.choice(MAU[k], size=rng.integers(2, 5), replace=False))
        chung = list(rng.choice(CHUNG, size=rng.integers(5, 9), replace=False))
        khac = []
        if rng.random() < do_kho:
            khac = list(rng.choice(MAU[lop[rng.integers(0, 3)]],
                                   size=rng.integers(1, 3), replace=False))
        cau = rieng + chung + khac
        rng.shuffle(cau)
        texts.append(" ".join(cau) + ".")
        y.append(k if rng.random() >= nhieu_nhan else lop[rng.integers(0, 3)])
    return texts, np.array(y)

texts, y = corpus()
print("so cau:", len(texts), "| phan bo lop:", {str(k): int((y == k).sum()) for k in np.unique(y)})
cv = StratifiedKFold(4, shuffle=True, random_state=42)
for nhan, vec in (("word 1-1", TfidfVectorizer()),
                  ("word 1-2 min_df=2", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
                  ("char_wb 3-5 min_df=2", TfidfVectorizer(analyzer="char_wb",
                                                           ngram_range=(3, 5), min_df=2))):
    pipe = make_pipeline(vec, LinearSVC(C=1, random_state=42, max_iter=5000))
    s = cross_val_score(pipe, texts, y, cv=cv, scoring="f1_macro")
    pipe.fit(texts, y)
    print("  %-22s fold %s | TB %.4f | dac trung %d"
          % (nhan, np.round(s, 4).tolist(), s.mean(), len(pipe[0].vocabulary_)))

import numpy as np
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score

CHUNG = ["lần này", "cửa hàng", "mình", "rất", "hơi", "khá", "không", "và", "nhưng", "thì",
         "hàng", "đơn", "mua", "lần đầu", "hôm qua", "ở đây", "giúp", "với", "cũng", "được"]
MAU = {
    "giao-hang": ["giao hàng", "vận chuyển", "shipper", "đóng gói", "kiện hàng",
                  "nhanh", "chậm", "trễ hẹn", "đúng giờ", "phí ship", "giao"],
    "chat-luong": ["sản phẩm", "chất lượng", "bị lỗi", "trầy xước", "rách",
                   "hỏng", "pin", "màn hình", "bền", "hàng"],
    "thai-do": ["nhân viên", "tư vấn", "thái độ", "nhiệt tình", "khó chịu",
                "chu đáo", "lễ phép", "hỗ trợ", "trả lời", "phục vụ"],
}

def corpus(n=600, seed=5, nhieu_nhan=0.08, do_kho=0.45):
    rng = np.random.default_rng(seed)
    lop = list(MAU)
    texts, y = [], []
    for i in range(n):
        k = lop[i % 3]
        rieng = list(rng.choice(MAU[k], size=rng.integers(2, 5), replace=False))
        chung = list(rng.choice(CHUNG, size=rng.integers(5, 9), replace=False))
        khac = []
        if rng.random() < do_kho:
            khac = list(rng.choice(MAU[lop[rng.integers(0, 3)]],
                                   size=rng.integers(1, 3), replace=False))
        cau = rieng + chung + khac
        rng.shuffle(cau)
        texts.append(" ".join(cau) + ".")
        y.append(k if rng.random() >= nhieu_nhan else lop[rng.integers(0, 3)])
    return texts, np.array(y)

def f1_pipe(t, y, cv):
    return cross_val_score(make_pipeline(TfidfVectorizer(),
                           LinearSVC(C=1, random_state=42, max_iter=5000)),
                           t, y, cv=cv, scoring="f1_macro").mean()

def f1_prefit(t, y, cv):
    X = TfidfVectorizer().fit_transform(t)
    return cross_val_score(LinearSVC(C=1, random_state=42, max_iter=5000),
                           X, y, cv=cv, scoring="f1_macro").mean()

print("ro ri idf: trung binh tren 15 seed")
for n in (30, 60, 150, 600):
    da, db = [], []
    for sd in range(15):
        t, y = corpus(n=n, seed=sd)
        cv = StratifiedKFold(3, shuffle=True, random_state=42)
        da.append(f1_pipe(t, y, cv))
        db.append(f1_prefit(t, y, cv))
    print("  n=%3d: pipeline %.4f | fit truoc %.4f | chenh %+.4f (lon nhat %+.4f)"
          % (n, np.mean(da), np.mean(db), np.mean(db) - np.mean(da),
             np.max(np.array(db) - np.array(da))))

texts, y = corpus()
cv = StratifiedKFold(4, shuffle=True, random_state=42)
nfc = [unicodedata.normalize("NFC", t) for t in texts]
nfd = [unicodedata.normalize("NFD", t) for t in texts]
kd = ["".join(c for c in unicodedata.normalize("NFD", t)
              if unicodedata.category(c) != "Mn") for t in texts]
v1, v2 = TfidfVectorizer().fit(nfc), TfidfVectorizer().fit(nfd)
print("\nNFC/NFD: do dai TB %.2f vs %.2f ky tu" % (np.mean([len(t) for t in nfc]),
                                                 np.mean([len(t) for t in nfd])))
print("  tu vung NFC %d | NFD %d | trung nhau %d"
      % (len(v1.vocabulary_), len(v2.vocabulary_),
         len(set(v1.vocabulary_) & set(v2.vocabulary_))))
print("  F1 NFC %.4f | NFD %.4f" % (f1_pipe(nfc, y, cv), f1_pipe(nfd, y, cv)))
print("  F1 khi nua dau NFC, nua sau NFD: %.4f"
      % f1_pipe(nfc[:300] + nfd[300:], y, cv))
print("  F1 khi bo dau: %.4f | tu vung %d (co dau %d)"
      % (f1_pipe(kd, y, cv), len(TfidfVectorizer().fit(kd).vocabulary_),
         len(v1.vocabulary_)))

import timeit
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

CHUNG = ["lần này", "cửa hàng", "mình", "rất", "hơi", "khá", "không", "và", "nhưng", "thì",
         "hàng", "đơn", "mua", "lần đầu", "hôm qua", "ở đây", "giúp", "với", "cũng", "được"]
MAU = {
    "giao-hang": ["giao hàng", "vận chuyển", "shipper", "đóng gói", "kiện hàng",
                  "nhanh", "chậm", "trễ hẹn", "đúng giờ", "phí ship", "giao"],
    "chat-luong": ["sản phẩm", "chất lượng", "bị lỗi", "trầy xước", "rách",
                   "hỏng", "pin", "màn hình", "bền", "hàng"],
    "thai-do": ["nhân viên", "tư vấn", "thái độ", "nhiệt tình", "khó chịu",
                "chu đáo", "lễ phép", "hỗ trợ", "trả lời", "phục vụ"],
}

def corpus(n=600, seed=5, nhieu_nhan=0.08, do_kho=0.45):
    rng = np.random.default_rng(seed)
    lop = list(MAU)
    texts, y = [], []
    for i in range(n):
        k = lop[i % 3]
        rieng = list(rng.choice(MAU[k], size=rng.integers(2, 5), replace=False))
        chung = list(rng.choice(CHUNG, size=rng.integers(5, 9), replace=False))
        khac = []
        if rng.random() < do_kho:
            khac = list(rng.choice(MAU[lop[rng.integers(0, 3)]],
                                   size=rng.integers(1, 3), replace=False))
        cau = rieng + chung + khac
        rng.shuffle(cau)
        texts.append(" ".join(cau) + ".")
        y.append(k if rng.random() >= nhieu_nhan else lop[rng.integers(0, 3)])
    return texts, np.array(y)

texts, y = corpus(n=600)
print("chi phi vector hoa (600 cau, trung binh %d ky tu/cau):"
      % np.mean([len(t) for t in texts]))
for nhan, kw in (("word 1-1", {}),
                 ("word 1-2 min_df=2", dict(ngram_range=(1, 2), min_df=2)),
                 ("char_wb 3-5 min_df=2", dict(analyzer="char_wb", ngram_range=(3, 5), min_df=2)),
                 ("char_wb 2-6 min_df=2", dict(analyzer="char_wb", ngram_range=(2, 6), min_df=2))):
    t = min(timeit.repeat(lambda: TfidfVectorizer(**kw).fit_transform(texts),
                          number=1, repeat=3))
    X = TfidfVectorizer(**kw).fit_transform(texts)
    print("  %-22s %7.2f ms | %5d dac trung | %7d khac 0 | do day %.3f"
          % (nhan, 1000 * t, X.shape[1], X.nnz, X.nnz / (X.shape[0] * X.shape[1])))

print("\nchi phi theo so cau:")
for n in (600, 6000, 60000):
    t_, _ = corpus(n=n)
    a = min(timeit.repeat(lambda: TfidfVectorizer().fit_transform(t_), number=1, repeat=3))
    b = min(timeit.repeat(lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                                 min_df=2).fit_transform(t_),
                          number=1, repeat=3))
    print("  n=%6d | word %8.1f ms | char_wb %8.1f ms | ti le %.1f lan | tu vung %5d vs %5d"
          % (n, 1000 * a, 1000 * b, b / a,
             len(TfidfVectorizer().fit(t_).vocabulary_),
             len(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 min_df=2).fit(t_).vocabulary_)))
