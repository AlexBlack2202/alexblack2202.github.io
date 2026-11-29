# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-chia-train-validation-test.md
from random import Random

rng = Random(42)
positive = list(range(200))
negative = list(range(200, 600))
rng.shuffle(positive)
rng.shuffle(negative)

train = positive[:120] + negative[:240]
valid = positive[120:160] + negative[240:320]
test = positive[160:] + negative[320:]
for name, ids in [("train", train), ("valid", valid), ("test", test)]:
    print(name, len(ids), sum(customer_id < 200 for customer_id in ids))
assert len(set(train + valid + test)) == 600

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(42)
y = np.repeat([1, 0], [200, 400])
X = np.column_stack((rng.poisson(2 + 2 * y), rng.integers(1, 31, len(y))))
ids = np.arange(len(y))

rest, test = train_test_split(ids, test_size=120, stratify=y, random_state=42)
train, valid = train_test_split(
    rest, test_size=120, stratify=y[rest], random_state=43
)
for name, idx in [("train", train), ("valid", valid), ("test", test)]:
    print(name, len(idx), int(y[idx].sum()))
assert len(np.unique(np.concatenate([train, valid, test]))) == len(ids)
assert (len(train), len(valid), len(test)) == (360, 120, 120)

scores = {}
for depth in (2, 5, 8):
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X[train], y[train])
    scores[depth] = balanced_accuracy_score(y[valid], tree.predict(X[valid]))
    print(f"depth {depth}: valid {scores[depth]:.3f}")

best = max(scores, key=lambda depth: (scores[depth], -depth))
final_tree = DecisionTreeClassifier(max_depth=best, random_state=42)
final_tree.fit(X[rest], y[rest])
score = balanced_accuracy_score(y[test], final_tree.predict(X[test]))
print(f"chosen {best}: test {score:.3f}")

import time
from statistics import median

import numpy as np
from sklearn.model_selection import train_test_split

y = np.repeat([1, 0], [200, 400])
ids = np.arange(len(y))
runs, batches = 2000, 5


def cut(idx, labels, n_out, seed):
    gen = np.random.default_rng(seed)
    positive = idx[labels == 1].copy()
    negative = idx[labels == 0].copy()
    gen.shuffle(positive)
    gen.shuffle(negative)
    n_pos = int(round(n_out * len(positive) / len(idx)))
    n_neg = n_out - n_pos
    out = np.concatenate([positive[:n_pos], negative[:n_neg]])
    keep = np.concatenate([positive[n_pos:], negative[n_neg:]])
    return keep, out


def split_by_hand():
    rest, test = cut(ids, y, 120, 42)
    train, valid = cut(rest, y[rest], 120, 43)
    return train, valid, test


def split_by_library():
    rest, test = train_test_split(ids, test_size=120, stratify=y, random_state=42)
    train, valid = train_test_split(rest, test_size=120, stratify=y[rest], random_state=43)
    return train, valid, test


def us_per_call(fn):
    fn()
    means = []
    for _ in range(batches):
        start = time.perf_counter()
        for _ in range(runs):
            fn()
        means.append((time.perf_counter() - start) / runs)
    return median(means) * 1e6


hand = us_per_call(split_by_hand)
lib = us_per_call(split_by_library)
train_a, valid_a, test_a = split_by_hand()
train, valid, test = split_by_library()
print("tu chia", len(train_a), len(valid_a), len(test_a), int(y[test_a].sum()))
print("sklearn", len(train), len(valid), len(test), int(y[test].sum()))
print(f"tu chia : {hand:.0f} us/lan")
print(f"sklearn : {lib:.0f} us/lan")
print(f"ty so   : {lib / hand:.1f} lan")
