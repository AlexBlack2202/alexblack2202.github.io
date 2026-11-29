# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-mae-rmse-r2-trong-hoi-quy.md
from math import sqrt
from statistics import mean

def metrics(actual, predicted):
    if len(actual) != len(predicted) or len(actual) < 2:
        raise ValueError("need matching samples")
    center = mean(actual)
    squared_ref = sum((value - center) ** 2 for value in actual)
    if squared_ref == 0:
        raise ValueError("R2 needs a nonconstant target in this example")

    errors = [truth - guess for truth, guess in zip(actual, predicted)]
    mae = mean(abs(error) for error in errors)
    squared_error = sum(error ** 2 for error in errors)
    return mae, sqrt(squared_error / len(actual)), 1 - squared_error / squared_ref

for name, guesses in [("model", [12, 18, 36]), ("guess 100", [100, 100, 100])]:
    mae, rmse, r2 = metrics([10, 20, 30], guesses)
    print(f"{name}: MAE {mae:.3f}, RMSE {rmse:.3f}, R2 {r2:.3f}")

import warnings

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

y = [10, 20, 30]
prediction = [12, 18, 36]
print(f"MAE {mean_absolute_error(y, prediction):.3f}")
print(f"RMSE {root_mean_squared_error(y, prediction):.3f}")
print(f"R2 {r2_score(y, prediction):.3f}")
print(f"constant mean R2 {r2_score(y, [20, 20, 20]):.3f}")

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for guesses in ([20, 20, 20], [20, 20, 21]):
        finite = r2_score([20, 20, 20], guesses)
        raw = r2_score([20, 20, 20], guesses, force_finite=False)
        print(f"constant target: default {finite}, raw {raw}")

import statistics
import time

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def vong_lap(actual, predicted):
    tong_lech = 0.0
    tong_binh_phuong = 0.0
    for that, doan in zip(actual, predicted):
        lech = that - doan
        tong_lech += abs(lech)
        tong_binh_phuong += lech * lech
    return tong_lech / len(actual), (tong_binh_phuong / len(actual)) ** 0.5


def vong_lap_tren_list(actual, predicted):
    that_list = actual.tolist()
    doan_list = predicted.tolist()
    tong_lech = 0.0
    tong_binh_phuong = 0.0
    for that, doan in zip(that_list, doan_list):
        lech = that - doan
        tong_lech += abs(lech)
        tong_binh_phuong += lech * lech
    return tong_lech / len(that_list), (tong_binh_phuong / len(that_list)) ** 0.5


def bang_thu_vien(actual, predicted):
    return (
        mean_absolute_error(actual, predicted),
        root_mean_squared_error(actual, predicted),
    )


def trung_vi_us(ham, lap=15):
    ham()  # chay am may mot lan, khong lay mau
    mau = []
    for _ in range(lap):
        bat_dau = time.perf_counter()
        ham()
        mau.append((time.perf_counter() - bat_dau) * 1e6)
    return statistics.median(mau)


ket_qua = {}
for n in (5_000, 50_000, 500_000):
    rng = np.random.default_rng(0)
    y_true = np.round(rng.normal(2_000.0, 500.0, n), 1)
    y_pred = np.round(y_true + rng.normal(0.0, 220.0, n), 1)
    tay = trung_vi_us(lambda: vong_lap(y_true, y_pred))
    danh_sach = trung_vi_us(lambda: vong_lap_tren_list(y_true, y_pred))
    sk = trung_vi_us(lambda: bang_thu_vien(y_true, y_pred))
    ket_qua[n] = (tay, danh_sach, sk)

print("so dong   ndarray us    list us  sklearn us  us/dong tay  us/dong sklearn  nhanh hon")
for n, (tay, danh_sach, sk) in ket_qua.items():
    print(f"{n:7d} {tay:12.1f} {danh_sach:10.1f} {sk:11.1f} {tay / n:11.3f} {sk / n:14.4f} {tay / sk:9.1f}x")

rng = np.random.default_rng(0)
y_true = np.round(rng.normal(2_000.0, 500.0, 50_000), 1)
y_pred = np.round(y_true + rng.normal(0.0, 220.0, 50_000), 1)
tay = vong_lap(y_true, y_pred)
sk = bang_thu_vien(y_true, y_pred)
print("MAE  tay", f"{tay[0]:.4f}", "sklearn", f"{sk[0]:.4f}")
print("RMSE tay", f"{tay[1]:.4f}", "sklearn", f"{sk[1]:.4f}")
print("lech lon nhat", f"{max(abs(tay[0] - sk[0]), abs(tay[1] - sk[1])):.2e}")
