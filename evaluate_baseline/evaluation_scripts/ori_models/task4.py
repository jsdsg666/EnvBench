"""PLOS ONE 10.1371/journal.pone.0305216, Eqs. 2–3 and Table 7, RF comparator."""
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler


class AerobicCOD:
    def fit(self, X, y):
        self.scale = MinMaxScaler().fit(X)
        self.model = TransformedTargetRegressor(
            regressor=RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
            transformer=MinMaxScaler(),
        )
        self.model.fit(self.scale.transform(X), y)
        self.parameter_count_ = sum(tree.tree_.node_count for tree in self.model.regressor_.estimators_)
        return self

    def predict(self, X):
        return self.model.predict(self.scale.transform(X))


def build():
    return AerobicCOD()
