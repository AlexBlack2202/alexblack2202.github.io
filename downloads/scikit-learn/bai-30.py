# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-phan-loai-nhieu-lop-va-nhieu-dau-ra.md
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, hamming_loss,
                             precision_recall_fscore_support)

truth = np.array([[1, 0, 1], [0, 1, 0]])
pred = np.array([[1, 1, 1], [0, 1, 0]])
print("Hamming loss 2 hang :", hamming_loss(truth, pred), "(= 1/6)")
print("subset accuracy     :", accuracy_score(truth, pred))
print("Hamming loss 1 hang :", hamming_loss(truth[:1], pred[:1]), "(= 1/3)")

y_true = np.array([0, 0, 0, 0, 0, 1, 1, 2, 2])
y_pred = np.array([0, 0, 0, 1, 1, 1, 0, 2, 0])
print("\nnhan that :", y_true.tolist())
print("du doan   :", y_pred.tolist())
P, R, F, S = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2])
print("%-6s %6s %6s %6s %6s" % ("lop", "prec", "recall", "F1", "so hang"))
for c in range(3):
    print("%-6d %6.4f %6.4f %6.4f %6d" % (c, P[c], R[c], F[c], S[c]))
print("\nmacro F1    = (%.4f + %.4f + %.4f)/3 = %.4f"
      % (F[0], F[1], F[2], F.mean()))
print("weighted F1 = (5*%.4f + 2*%.4f + 2*%.4f)/9 = %.4f"
      % (F[0], F[1], F[2], np.average(F, weights=S)))
print("micro F1    = %.4f (accuracy = %.4f)"
      % (f1_score(y_true, y_pred, average="micro"), accuracy_score(y_true, y_pred)))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import type_of_target

cac_dang = {
    "nhi phan": np.array([0, 1, 1, 0]),
    "nhieu lop": np.array([0, 1, 2, 1]),
    "nhieu nhan (chi bao)": np.array([[1, 0, 1], [0, 1, 0]]),
    "nhieu dau ra (lien tuc)": np.array([[0.5, 1.2], [2.0, 3.1]]),
    "nhieu lop - nhieu dau ra": np.array([[0, 1], [2, 1]]),
}
for ten, y in cac_dang.items():
    print("%-26s shape %-9s -> %s" % (ten, str(y.shape), type_of_target(y)))

def du_lieu(n=3000, seed=47):
    """Ba nhom phan hoi: khen, hoi, che (che rat hiem)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    s0 = 1.2 * X[:, 0] - 0.6 * X[:, 1]
    s1 = -0.4 * X[:, 0] + 1.3 * X[:, 2] + 0.5
    s2 = 1.0 * X[:, 3] - 1.1 * X[:, 4] - 2.4
    S = np.column_stack([s0, s1, s2]) + rng.normal(0, 0.9, (n, 3))
    return X, np.argmax(S, axis=1)

X, y = du_lieu()
print("\nso hang %d | ty le tung lop %s"
      % (len(y), np.round(np.bincount(y) / len(y), 3).tolist()))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
for ten, mo in [
    ("logistic (mac dinh)", make_pipeline(StandardScaler(),
                                          LogisticRegression(max_iter=1000))),
    ("logistic OneVsRest", OneVsRestClassifier(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))),
]:
    mo.fit(Xtr, ytr)
    du_doan = mo.predict(Xte)
    print("%-22s acc %.4f | F1 macro %.4f | F1 weighted %.4f | F1 micro %.4f"
          % (ten, accuracy_score(yte, du_doan),
             f1_score(yte, du_doan, average="macro"),
             f1_score(yte, du_doan, average="weighted"),
             f1_score(yte, du_doan, average="micro")))
    print("   F1 tung lop:", np.round(f1_score(yte, du_doan, average=None), 3).tolist())

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, hamming_loss
from sklearn.model_selection import train_test_split
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=4000, seed=51):
    """Ba chu de: giao_hang, dong_goi, gia_ca. Hai nhan dau co tuong quan."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    giao_hang = (X[:, 0] + rng.normal(0, 0.9, n) > 0).astype(int)
    dong_goi = np.where(giao_hang == 1,
                        (X[:, 1] + rng.normal(0, 1.4, n) > -1.0).astype(int),
                        (X[:, 1] + rng.normal(0, 1.4, n) > 1.2).astype(int))
    gia_ca = (X[:, 2] - 0.3 + rng.normal(0, 1.0, n) > 0).astype(int)
    return X, np.column_stack([giao_hang, dong_goi, gia_ca])

X, Y = du_lieu()
print("so hang %d | ty le tung nhan %s" % (len(Y), np.round(Y.mean(axis=0), 3).tolist()))
print("tuong quan giua cac nhan:")
print(np.round(np.corrcoef(Y.T), 3).tolist())
print("so nhan trung binh moi phan hoi: %.2f" % Y.sum(axis=1).mean())
Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.3, random_state=42)
nen = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
print("%-32s %11s %9s %9s %14s" % ("mo hinh", "subset acc", "hamming",
                                   "F1 micro", "recall tung nhan"))
for ten, mo in [
    ("MultiOutputClassifier", MultiOutputClassifier(nen)),
    ("ClassifierChain (0,1,2)", ClassifierChain(nen, order=[0, 1, 2])),
    ("ClassifierChain (2,1,0)", ClassifierChain(nen, order=[2, 1, 0])),
]:
    mo.fit(Xtr, Ytr)
    P = mo.predict(Xte)
    recall = ((P == 1) & (Yte == 1)).sum(axis=0) / Yte.sum(axis=0)
    print("%-32s %11.4f %9.4f %9.4f %14s"
          % (ten, accuracy_score(Yte, P), hamming_loss(Yte, P),
             f1_score(Yte, P, average="micro"), np.round(recall, 3).tolist()))

import timeit
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(13)
n, so_lop = 20000, 5
X = rng.normal(size=(n, 12))
S = np.column_stack([X[:, j] + rng.normal(0, 1.2, n) for j in range(so_lop)])
y = np.argmax(S, axis=1)
Y = np.column_stack([(y == j).astype(int) for j in range(so_lop)])
Xq = rng.normal(size=(3000, 12))
nen = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
print("5 lop, 20.000 hang | %-36s %9s %11s" % ("mo hinh", "fit (ms)", "cham diem (ms)"))
for ten, tao in [
    ("logistic multinomial (1 mo hinh)", nen),
    ("OneVsRest (5 mo hinh nhi phan)", lambda: OneVsRestClassifier(nen())),
    ("MultiOutputClassifier (5 cot)", lambda: MultiOutputClassifier(nen())),
    ("ClassifierChain (5 mo hinh noi tiep)", lambda: ClassifierChain(nen())),
]:
    dich = y if "multinomial" in ten else Y
    t1 = min(timeit.repeat(lambda: tao().fit(X, dich), number=1, repeat=2))
    mo = tao().fit(X, dich)
    t2 = min(timeit.repeat(lambda: mo.predict(Xq), number=20, repeat=2)) / 20
    print("%-36s %9.0f %11.2f" % (ten, t1 * 1e3, t2 * 1e3))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def du_lieu(n=3000, seed=47):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    s0 = 1.2 * X[:, 0] - 0.6 * X[:, 1]
    s1 = -0.4 * X[:, 0] + 1.3 * X[:, 2] + 0.5
    s2 = 1.0 * X[:, 3] - 1.1 * X[:, 4] - 2.4
    S = np.column_stack([s0, s1, s2]) + rng.normal(0, 0.9, (n, 3))
    return X, np.argmax(S, axis=1)

CHI_PHI = np.array([[0, 5, 40],      # that la khen
                    [15, 0, 25],     # that la hoi
                    [120, 60, 0]])   # that la che
X, y = du_lieu()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
dem = np.bincount(yte, minlength=3)
print("test %d phan hoi | %d khen, %d hoi, %d che" % (len(yte), dem[0], dem[1], dem[2]))
print("luat 'chuyen het sang hoi': chi phi %d nghin dong"
      % int(CHI_PHI[np.arange(3), np.full(3, 1)].dot(dem)))
print("%-24s %10s %10s %10s %14s" % ("mo hinh", "F1 macro", "F1 weighted",
                                     "acc", "chi phi (nghin)"))
for ten, mo in [
    ("multinomial", make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=1000))),
    ("OneVsRest", OneVsRestClassifier(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))),
]:
    mo.fit(Xtr, ytr)
    du_doan = mo.predict(Xte)
    chi_phi = int(CHI_PHI[yte, du_doan].sum())
    print("%-24s %10.4f %10.4f %10.4f %14d"
          % (ten, f1_score(yte, du_doan, average="macro"),
             f1_score(yte, du_doan, average="weighted"),
             (du_doan == yte).mean(), chi_phi))
    cm = confusion_matrix(yte, du_doan)
    print("   nham lan (hang that, cot du doan):")
    print(cm)
    print("   che duoc chuyen dung: %d/%d = %.3f" % (cm[2, 2], dem[2], cm[2, 2] / dem[2]))
