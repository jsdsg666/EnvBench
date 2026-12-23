"""Yan et al. (2026) Table 1, persistence comparator at a 15-minute horizon."""


class Persistence:
    def fit(self, X, y):
        self.parameter_count_ = 0
        return self

    def predict(self, X):
        return X["recent_n2o"].to_numpy(copy=True)


def build():
    return Persistence()
