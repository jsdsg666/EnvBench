import numpy as np
from catboost import CatBoostRegressor
from sklearn.preprocessing import MinMaxScaler


class Photocatalysis:
    # Element category and illumination type are integer codes (§2.4).
    continuous = [i for i in range(23) if i not in (0, 18)]

    def _inputs(self, X, fit=False):
        values = np.array(X, dtype=float, copy=True)
        continuous = values[:, self.continuous]
        if fit:
            self.scaler = MinMaxScaler().fit(continuous)
        values[:, self.continuous] = self.scaler.transform(continuous)
        return values

    def fit(self, X, y):
        self.model = CatBoostRegressor(
            border_count=32, depth=6, iterations=200, l2_leaf_reg=1,
            learning_rate=0.2, random_seed=42, thread_count=1,
            verbose=False, allow_writing_files=False,
        )
        self.model.fit(self._inputs(X, fit=True), np.asarray(y) / 100)
        leaves = self.model.get_tree_leaf_counts()
        self.parameter_count_ = 1 + int(leaves.sum() + np.log2(leaves).sum())
        return self

    def predict(self, X):
        return self.model.predict(self._inputs(X)) * 100


def build():
    return Photocatalysis()
