"""Total nitrogen linear regression with the paper's 28 predictors."""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


class TotalNitrogen:
    def _transform(self, X):
        x = np.asarray(X, dtype=float)
        return np.column_stack((self.scaler.transform(x[:, :7]), x[:, 7:]))

    def fit(self, X, y):
        self.scaler = StandardScaler().fit(np.asarray(X, dtype=float)[:, :7])
        self.model = LinearRegression().fit(self._transform(X), np.asarray(y).ravel())
        self.parameter_count_ = self.model.coef_.size + 1
        return self

    def predict(self, X):
        return self.model.predict(self._transform(X))


def build():
    return TotalNitrogen()
