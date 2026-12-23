"""Matérn Gaussian process for photocatalytic wastewater treatment."""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler


class DegradationGPR:
    def fit(self, X, y):
        self.scale = StandardScaler().fit(X)
        kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(X.shape[1]), nu=1.5) + WhiteKernel(0.01)
        self.model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=42)
        self.model.fit(self.scale.transform(X), y)
        self.parameter_count_ = self.model.kernel_.n_dims + self.model.alpha_.size
        return self

    def predict(self, X):
        return self.model.predict(self.scale.transform(X))


def build():
    return DegradationGPR()
