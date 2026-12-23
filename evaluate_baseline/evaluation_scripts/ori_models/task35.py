"""SBR 30 °C, Table 2 entry 696. Average predictions of the ten training folds."""
import numpy as np
from sklearn.model_selection import KFold
from sklearn.svm import SVR


class SBR:
    def fit(self, X, y):
        x, target = np.asarray(X), np.asarray(y).ravel()
        folds = KFold(10, shuffle=True, random_state=42)
        self.models = [SVR(kernel="rbf", C=128, gamma=0.125, epsilon=0.01).fit(x[i], target[i])
                       for i, _ in folds.split(x)]
        self.parameter_count_ = sum(m.support_vectors_.size + m.dual_coef_.size + 1 for m in self.models)
        return self

    def predict(self, X):
        return np.mean([m.predict(np.asarray(X)) for m in self.models], axis=0)


def build():
    return SBR()
