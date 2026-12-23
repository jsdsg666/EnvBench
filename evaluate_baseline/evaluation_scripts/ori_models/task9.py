"""Khalil et al., Water Research 2023, reduced-feature AdaBoost."""
import numpy as np
from sklearn.ensemble import AdaBoostRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeRegressor


class CarrouselAdaBoost:
    def fit(self, X, y):
        self.sx = MinMaxScaler().fit(X)
        y = np.asarray(y).reshape(-1, 1)
        self.sy = MinMaxScaler().fit(y)
        self.model = AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=18), n_estimators=800,
            learning_rate=1, loss='square', random_state=42)
        self.model.fit(self.sx.transform(X), self.sy.transform(y).ravel())
        self.parameter_count_ = sum(t.tree_.node_count + 1 for t in self.model.estimators_)
        return self

    def predict(self, X):
        values = self.model.predict(self.sx.transform(X))
        return self.sy.inverse_transform(values.reshape(-1, 1)).ravel()


def build():
    return CarrouselAdaBoost()
