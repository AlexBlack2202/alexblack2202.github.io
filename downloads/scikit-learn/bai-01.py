# Extracted from content/courses/scikit-learn/2026-11-28-scikit-learn-cai-dat-va-thi-nghiem-dau-tien.md
import numpy as np

x = np.array([20.0, 25.0, 30.0])
y = np.array([30.0, 40.0, 50.0])

x_bar, y_bar = x.mean(), y.mean()
sxx = ((x - x_bar) ** 2).sum()
sxy = ((x - x_bar) * (y - y_bar)).sum()
beta = sxy / sxx
alpha = y_bar - beta * x_bar

print(round(beta, 6), round(alpha, 6), round(beta * 28 + alpha, 6))

import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression

X = np.array([[20.], [25.], [30.]])
y = np.array([30., 40., 50.])

model = LinearRegression().fit(X, y)
print("sklearn", sklearn.__version__)
print("slope", model.coef_.round(6))
print("intercept", round(float(model.intercept_), 6))
print("28 C", model.predict([[28.]]).round(6))
print("r2", round(float(model.score(X, y)), 6))

import numpy as np
from scipy import linalg
from sklearn.linear_model import LinearRegression

X = np.array([[20.], [25.], [30.]])
y = np.array([30., 40., 50.])

Xc = X - X.mean(axis=0)
yc = y - y.mean()
coef, _, rank, singular = linalg.lstsq(Xc, yc)
intercept = float(y.mean() - (X.mean(axis=0) * coef).sum())
print("lstsq", coef.round(6), round(intercept, 6), rank)

model = LinearRegression().fit(X, y)
print("sklearn", model.coef_.round(6), round(float(model.intercept_), 6), model.rank_)
print("score", round(float(model.score(X, y)), 6))

import numpy as np
from sklearn.linear_model import LinearRegression

week_x = np.array([[20.], [22.], [25.], [27.], [30.], [31.], [33.]])
week_y = np.array([31., 33., 38., 41., 49., 47., 53.])

week = LinearRegression().fit(week_x, week_y)
pred = week.predict(week_x)
print(round(float(week.coef_[0]), 6), round(float(week.intercept_), 6))
print((week_y - pred).round(4).tolist())
print(round(float(week.score(week_x, week_y)), 6))
print(round(float(np.abs(week_y - pred).mean()), 6))
