"""RSC Advances 10.1039/d5ra05229g, random forest regressor."""
from sklearn.ensemble import RandomForestRegressor


class Chromium:
    def fit(self, X, y):
        self.model = RandomForestRegressor(n_estimators=600, min_samples_split=4,
            min_samples_leaf=2, max_features="sqrt", bootstrap=True, random_state=2025, n_jobs=1)
        self.model.fit(X, y)
        self.parameter_count_ = sum(t.tree_.node_count for t in self.model.estimators_)
        return self

    def predict(self, X):
        return self.model.predict(X)


def build():
    return Chromium()
