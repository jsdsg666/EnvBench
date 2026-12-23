"""Debnath et al. (2026), Section 2.3, XGBoost with standardized predictors."""
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


class Nitrogen:
    def fit(self, X, y):
        self.scaler = StandardScaler()
        self.xgb = XGBRegressor(n_estimators=100, learning_rate=0.3, max_depth=6,
                                random_state=42, n_jobs=1)
        self.xgb.fit(self.scaler.fit_transform(X), y)
        self.parameter_count_ = 1 + len(self.xgb.get_booster().trees_to_dataframe())
        return self

    def predict(self, X):
        return self.xgb.predict(self.scaler.transform(X))


def build():
    return Nitrogen()
