# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-baseline-dummy-va-muc-tieu-kinh-doanh.md
from statistics import mean, median

observed = [40, 60, 800]
for label, guess in [("median", median(observed)), ("mean", mean(observed))]:
    distances = [abs(actual - guess) for actual in observed]
    mae = mean(distances)
    mse = mean(distance ** 2 for distance in distances)
    print(f"{label}: guess {guess} | MAE {mae:.2f} | MSE {mse:.2f}")

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error

X_train = [[0]] * 3
X_test = [[0]] * 3
y_train = [40, 60, 800]
y_test = [45, 65, 90]

for strategy in ("median", "mean"):
    model = DummyRegressor(strategy=strategy).fit(X_train, y_train)
    prediction = model.predict(X_test)
    print(f"{strategy}: guess {prediction[0]:.0f} | test MAE {mean_absolute_error(y_test, prediction):.2f}")

clf = DummyClassifier(strategy="most_frequent").fit([[0]] * 6, [0, 0, 0, 0, 1, 1])
y_test_class = [0, 0, 0, 0, 1]
prediction = clf.predict([[0]] * len(y_test_class))
print(f"accuracy {accuracy_score(y_test_class, prediction):.2f}")
print(f"balanced accuracy {balanced_accuracy_score(y_test_class, prediction):.2f}")

import time
from statistics import median

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error

y_train = np.array([40.0, 60.0, 800.0])
y_test = np.array([45.0, 65.0, 90.0])
X = np.zeros((3, 1))
X_new = np.zeros((3, 1))
runs, batches = 2000, 5


def guess_numpy():
    return float(np.median(y_train))


def guess_dummy():
    model = DummyRegressor(strategy="median").fit(X, y_train)
    return float(model.predict(X_new)[0])


def mae_by_loop(actual, predicted):
    total = 0.0
    for a, p in zip(actual, predicted):
        total += abs(a - p)
    return total / len(actual)


predicted = np.full(len(y_test), guess_numpy())


def mae_hand():
    return mae_by_loop(y_test, predicted)


def mae_library():
    return float(mean_absolute_error(y_test, predicted))


def us_per_call(fn):
    fn()
    means = []
    for _ in range(batches):
        start = time.perf_counter()
        for _ in range(runs):
            fn()
        means.append((time.perf_counter() - start) / runs)
    return median(means) * 1e6


print(f"hang so: numpy {guess_numpy():.1f} | DummyRegressor {guess_dummy():.1f}")
print(f"MAE    : vong lap {mae_hand():.2f} | sklearn {mae_library():.2f}")
numpy_us = us_per_call(guess_numpy)
dummy_us = us_per_call(guess_dummy)
loop_us = us_per_call(mae_hand)
lib_us = us_per_call(mae_library)
print(f"numpy {numpy_us:.1f} us | DummyRegressor {dummy_us:.1f} us")
print(f"vong lap {loop_us:.1f} us | mean_absolute_error {lib_us:.1f} us")
print(f"ty so  : hang so {dummy_us / numpy_us:.1f} lan | MAE {lib_us / loop_us:.1f} lan")
