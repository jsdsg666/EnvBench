"""Zhang et al. 2025. Feature set C, TFe, Table S4."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


class WetlandIron:
    def fit(self, X, y):
        self.sx = StandardScaler().fit(X)
        y = np.asarray(y).reshape(-1, 1)
        self.sy = StandardScaler().fit(y)
        self.model = XGBRegressor(n_estimators=100, learning_rate=0.1,
                                   max_depth=5, random_state=42, n_jobs=1)
        self.model.fit(self.sx.transform(X), self.sy.transform(y).ravel())
        self.parameter_count_ = 1 + len(self.model.get_booster().trees_to_dataframe())
        return self

    def predict(self, X):
        values = self.model.predict(self.sx.transform(X))
        return self.sy.inverse_transform(values.reshape(-1, 1)).ravel()


def build():
    return WetlandIron()
