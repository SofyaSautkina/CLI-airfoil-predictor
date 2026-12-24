import numpy as np


def aero_features(X):
  X = np.asarray(X, dtype=float)
  alpha = X[:, 0]
  t = X[:, 1]
  return np.column_stack([
      alpha,
      t,
      alpha**2,
      alpha * t,
      (alpha**2) * t,
      t**2,
  ])