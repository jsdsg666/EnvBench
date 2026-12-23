from xgboost import XGBRegressor


class BoostedTrees(XGBRegressor):
    def fit(self, X, y):
        super().fit(X, y)
        self.parameter_count_ = len(self.get_booster().trees_to_dataframe()) + 1
        return self


def build():
    return BoostedTrees(n_estimators=100, max_depth=5, learning_rate=0.1, n_jobs=1, random_state=42)
