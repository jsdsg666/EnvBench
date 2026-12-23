import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler


class NormalizedForest:
    def fit(self, X, y):
        self.sx = MinMaxScaler()
        self.sy = MinMaxScaler()
        inputs = self.sx.fit_transform(X)
        target = self.sy.fit_transform(np.asarray(y).reshape(-1, 1)).ravel()
        self.rf = RandomForestRegressor(n_estimators=42, max_depth=9, min_samples_split=2, min_samples_leaf=1, random_state=42, n_jobs=1)
        self.rf.fit(inputs, target)
        self.parameter_count_ = sum(tree.tree_.node_count for tree in self.rf.estimators_)
        return self

    def predict(self, X):
        prediction = self.rf.predict(self.sx.transform(X))
        return self.sy.inverse_transform(prediction.reshape(-1, 1)).ravel()


def build():
    return NormalizedForest()
