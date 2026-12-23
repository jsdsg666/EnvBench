import numpy as np
from xgboost import XGBRegressor


class PesticideRemoval(XGBRegressor):
    def fit(self, X, y):
        super().fit(np.asarray(X), y)
        self.parameter_count_ = 1 + sum(len(t.splitlines()) for t in self.get_booster().get_dump())
        return self


def build():
    return PesticideRemoval(learning_rate=0.05, n_estimators=700, max_depth=8, min_child_weight=8, seed=0, subsample=0.7, colsample_bytree=1, gamma=0, reg_alpha=0, reg_lambda=4, n_jobs=1)
