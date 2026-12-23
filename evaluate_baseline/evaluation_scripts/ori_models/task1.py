import numpy as np
from xgboost import XGBRegressor


class IsmailiaBOD:
    """Farghaly et al., doi:10.1016/j.jenvman.2026.130281, Tables S6 and S9a (Y1).

    Fit the published settings to all three stages with the 11 task1 predictors.
    The loader takes ln(Coliform_inf). Table S7 uses three annual fits.
    The paper mean and the pooled benchmark score are reported separately.
    """

    def fit(self, X, y):
        self.model = XGBRegressor(
            n_estimators=300, max_depth=7, learning_rate=0.05, subsample=0.7,
            colsample_bytree=0.8, random_state=42, n_jobs=1,
        ).fit(X, y)
        # Count one base score, each internal split threshold and each leaf value.
        self.parameter_count_ = 1 + len(self.model.get_booster().trees_to_dataframe())
        return self

    def predict(self, X):
        return self.model.predict(X)


build = IsmailiaBOD
