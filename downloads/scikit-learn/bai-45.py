# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-du-an-du-bao-nhu-cau-va-backtest.md
import math
import numpy as np

that = np.array([40.0, 50.0, 45.0])
du_bao = np.array([38.0, 52.0, 44.0])
sai = np.abs(that - du_bao)
print("sai so tuyet doi:", sai.tolist())
print("MAE  = %d/3 = %.4f" % (sai.sum(), sai.mean()))
print("RMSE = sqrt(%d/3) = %.4f" % ((sai ** 2).sum(), math.sqrt((sai ** 2).mean())))
print("bias = %+.4f  (duong = du bao cao hon thuc te)" % (du_bao - that).mean())

# san nhieu Poisson cua dung chuoi dung trong ca bai
rng = np.random.default_rng(7)
t = np.arange(240)
nhiet = 27 + 4 * np.sin(2 * np.pi * t / 365.0) + rng.normal(0, 1.2, 240)
mu = 30 + 0.03 * t + 11 * (t % 7 >= 5) + 14 * ((t % 14) == 3) + 0.8 * (nhiet - 27)
ban = rng.poisson(np.maximum(mu, 1)).astype(float)
print("\nchuoi: TB %.2f ly/ngay | min %d | max %d | tong %d"
      % (ban.mean(), ban.min(), ban.max(), ban.sum()))
sigma = math.sqrt(ban.mean())
san = sigma * math.sqrt(2 / math.pi)
print("sd Poisson = sqrt(%.2f) = %.2f" % (ban.mean(), sigma))
print("MAE toi thieu = 0.798 * sigma = %.2f" % san)

# doc lai ba con so do duoc, khong tinh lai mo hinh
do_duoc = {"baseline lag7": 8.619, "mo hinh co lag (1 buoc)": 5.351,
           "mo hinh chi dung lich": 5.001, "cuon chieu 42 ngay": 6.066}
for ten, mae in do_duoc.items():
    print("  %-26s MAE %.3f | cach san %+.1f%%" % (ten, mae, 100 * (mae / san - 1)))
print("\nbaseline / mo hinh tot nhat = %.2f lan" % (8.619 / 5.001))

import numpy as np
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

def chuoi_ngay(n=240, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(n); dow = t % 7
    weekend = (dow >= 5).astype(float)
    promo = ((t % 14) == 3).astype(float)
    temp = 27 + 4 * np.sin(2 * np.pi * t / 365.0) + rng.normal(0, 1.2, n)
    mu = 30 + 0.03 * t + 11 * weekend + 14 * promo + 0.8 * (temp - 27)
    return dict(day=t, weekend=weekend, promo=promo, temperature=temp,
                sales=rng.poisson(np.maximum(mu, 1)).astype(float))

d = chuoi_ngay()
rng = np.random.default_rng(17)
d["temperature_forecast"] = d["temperature"] + rng.normal(0, 1.5, len(d["temperature"]))
s = d["sales"]

def lag(a, k):
    o = np.full(len(a), np.nan); o[k:] = a[:-k]; return o

d["lag1"] = lag(s, 1); d["lag7"] = lag(s, 7)
F = ["day", "weekend", "promo", "temperature_forecast", "lag1", "lag7"]
X = np.column_stack([d[f] for f in F]); y = s
ok = ~np.isnan(X).any(1)
X, y, ngay = X[ok], y[ok], d["day"][ok]
dev, test = ngay < 198, ngay >= 198
print("dev %d ngay | test %d ngay" % (dev.sum(), test.sum()))

def tim(cols):
    i = [F.index(c) for c in cols]
    g = GridSearchCV(HistGradientBoostingRegressor(early_stopping=False, max_iter=200,
                                                   random_state=42),
                     {"max_leaf_nodes": [7, 15], "learning_rate": [0.05, 0.1]},
                     cv=TimeSeriesSplit(n_splits=3), scoring="neg_mean_absolute_error",
                     n_jobs=1, error_score="raise")
    g.fit(X[dev][:, i], y[dev])
    return g, g.predict(X[test][:, i])

COT = ["day", "weekend", "promo", "temperature_forecast"]
g, p = tim(COT)
print("lich: %s | CV MAE %.3f | test MAE %.3f | bias %+.3f"
      % (g.best_params_, -g.best_score_, mean_absolute_error(y[test], p),
         np.mean(p - y[test])))
g2, p2 = tim(F)
print("+lag: %s | CV MAE %.3f | test MAE %.3f | bias %+.3f"
      % (g2.best_params_, -g2.best_score_, mean_absolute_error(y[test], p2),
         np.mean(p2 - y[test])))
b7 = X[test][:, F.index("lag7")]
print("baseline lag7: CV MAE %.3f | test MAE %.3f | bias %+.3f"
      % (mean_absolute_error(y[dev], X[dev][:, F.index("lag7")]),
         mean_absolute_error(y[test], b7), np.mean(b7 - y[test])))
print("CV MAE cua luoi (lich): %.3f - %.3f"
      % (-g.cv_results_["mean_test_score"].max(), -g.cv_results_["mean_test_score"].min()))

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

def chuoi_ngay(n=240, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(n); dow = t % 7
    weekend = (dow >= 5).astype(float)
    promo = ((t % 14) == 3).astype(float)
    temp = 27 + 4 * np.sin(2 * np.pi * t / 365.0) + rng.normal(0, 1.2, n)
    mu = 30 + 0.03 * t + 11 * weekend + 14 * promo + 0.8 * (temp - 27)
    return dict(day=t, weekend=weekend, promo=promo, temperature=temp,
                sales=rng.poisson(np.maximum(mu, 1)).astype(float))

d = chuoi_ngay()
rng = np.random.default_rng(17)
d["temperature_forecast"] = d["temperature"] + rng.normal(0, 1.5, len(d["temperature"]))
s = d["sales"]

def lag(a, k):
    o = np.full(len(a), np.nan); o[k:] = a[:-k]; return o

d["lag1"] = lag(s, 1); d["lag7"] = lag(s, 7)
F = ["day", "weekend", "promo", "temperature_forecast", "lag1", "lag7"]
X = np.column_stack([d[f] for f in F]); y = s
ok = ~np.isnan(X).any(1)
X, y = X[ok], y[ok]
dev = np.arange(len(y)) < 191
HP = dict(early_stopping=False, max_iter=200, max_leaf_nodes=7, learning_rate=0.05,
          random_state=42)
COT = ["day", "weekend", "promo", "temperature_forecast"]
i_lich = [F.index(c) for c in COT]
t = y[~dev]

m_lich = HistGradientBoostingRegressor(**HP).fit(X[dev][:, i_lich], y[dev])
p_lich = m_lich.predict(X[~dev][:, i_lich])
print("A) chi dung lich, du bao thang 42 ngay : MAE %.3f | bias %+.3f"
      % (mean_absolute_error(t, p_lich), np.mean(p_lich - t)))

m_lag = HistGradientBoostingRegressor(**HP).fit(X[dev], y[dev])
p_lag = m_lag.predict(X[~dev])
print("B) co lag, CHAM 1 BUOC (lag la so that): MAE %.3f | bias %+.3f"
      % (mean_absolute_error(t, p_lag), np.mean(p_lag - t)))

start = int(np.where(~dev)[0][0])
hist = list(y[:start]); cuon = []
for h in range(len(t)):
    row = np.array([[start + h, d["weekend"][start + h], d["promo"][start + h],
                     d["temperature_forecast"][start + h], hist[-1], hist[-7]]])
    q = float(m_lag.predict(row)[0]); cuon.append(q); hist.append(q)
cuon = np.array(cuon)
print("C) co lag, CUON CHIEU 42 ngay           : MAE %.3f | bias %+.3f"
      % (mean_absolute_error(t, cuon), np.mean(cuon - t)))
for a, b in ((0, 7), (7, 14), (14, 28), (28, 42)):
    print("     chan %2d-%2d: MAE %.3f | bias %+.3f"
          % (a + 1, b, mean_absolute_error(t[a:b], cuon[a:b]), np.mean(cuon[a:b] - t[a:b])))
b7 = X[~dev][:, F.index("lag7")]
print("D) baseline lag7                        : MAE %.3f | bias %+.3f"
      % (mean_absolute_error(t, b7), np.mean(b7 - t)))

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

def chuoi_ngay(n=240, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(n); dow = t % 7
    weekend = (dow >= 5).astype(float)
    promo = ((t % 14) == 3).astype(float)
    temp = 27 + 4 * np.sin(2 * np.pi * t / 365.0) + rng.normal(0, 1.2, n)
    mu = 30 + 0.03 * t + 11 * weekend + 14 * promo + 0.8 * (temp - 27)
    return dict(day=t, weekend=weekend, promo=promo, temperature=temp,
                sales=rng.poisson(np.maximum(mu, 1)).astype(float))

d = chuoi_ngay()
rng = np.random.default_rng(17)
d["temperature_forecast"] = d["temperature"] + rng.normal(0, 1.5, len(d["temperature"]))
s = d["sales"]

def lag(a, k):
    o = np.full(len(a), np.nan); o[k:] = a[:-k]; return o

d["lag1"] = lag(s, 1); d["lag7"] = lag(s, 7)
F = ["day", "weekend", "promo", "temperature_forecast", "lag1", "lag7"]
X = np.column_stack([d[f] for f in F]); y = s
ok = ~np.isnan(X).any(1)
X, y, ngay = X[ok], y[ok], d["day"][ok]
dev, test = ngay < 198, ngay >= 198
COT = ["day", "weekend", "promo", "temperature_forecast"]
i_lich = [F.index(c) for c in COT]
m = HistGradientBoostingRegressor(early_stopping=False, max_iter=200, max_leaf_nodes=7,
                                  learning_rate=0.05, random_state=42)
m.fit(X[dev][:, i_lich], y[dev])
p = m.predict(X[test][:, i_lich]); t = y[test]
b7 = X[test][:, F.index("lag7")]
e, eb = np.abs(p - t), np.abs(b7 - t)
w = d["weekend"][ok][test]; pm = d["promo"][ok][test]; dw = ngay[test] % 7
print("tong hop: mo hinh lich MAE %.3f | baseline %.3f | ti le %.2f lan"
      % (e.mean(), eb.mean(), eb.mean() / e.mean()))
for ten, mA, mB, cnt in (("ngay thuong", e[w == 0], eb[w == 0], (w == 0).sum()),
                         ("cuoi tuan", e[w == 1], eb[w == 1], (w == 1).sum()),
                         ("ngay promo", e[pm == 1], eb[pm == 1], (pm == 1).sum()),
                         ("khong promo", e[pm == 0], eb[pm == 0], (pm == 0).sum())):
    print("  %-12s mo hinh %.3f | baseline %.3f (n=%d)" % (ten, mA.mean(), mB.mean(), cnt))
print("theo thu trong tuan (mo hinh):",
      " ".join("%d:%.2f" % (k, e[dw == k].mean()) for k in range(7)))
print("\ncung sai so do, bon thang do:")
print("  MAE %.3f | RMSE %.3f | MAPE %.2f%% | bias %+.3f"
      % (e.mean(), np.sqrt((e ** 2).mean()), 100 * np.mean(e / t), np.mean(p - t)))
print("  baseline: MAE %.3f | RMSE %.3f | MAPE %.2f%% | bias %+.3f"
      % (eb.mean(), np.sqrt((eb ** 2).mean()), 100 * np.mean(eb / t), np.mean(b7 - t)))
