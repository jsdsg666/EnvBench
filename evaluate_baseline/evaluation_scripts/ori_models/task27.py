from sklearn.ensemble import RandomForestRegressor


class RandomForest(RandomForestRegressor):
    def fit(self, X, y):
        super().fit(X, y)
        self.parameter_count_ = sum(t.tree_.node_count for t in self.estimators_)
        return self


def build():
    return RandomForest(n_estimators=450, max_features=3, random_state=42, n_jobs=1)
