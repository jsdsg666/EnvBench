"""Emission flux model using TPE optima read from Fig. 3B."""
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor


class WetlandFlux:
    def fit(self, X, y):
        self.scaler = MinMaxScaler()
        self.xgb = XGBRegressor(
            n_estimators=10, learning_rate=0.377, max_depth=4, subsample=0.864,
            reg_lambda=24.1, colsample_bytree=0.88, colsample_bynode=0.514,
            min_child_weight=0.002, reg_alpha=0.70, random_state=42, n_jobs=1,
        )
        self.xgb.fit(self.scaler.fit_transform(X), y)
        self.parameter_count_ = 1 + len(self.xgb.get_booster().trees_to_dataframe())
        return self

    def predict(self, X):
        return self.xgb.predict(self.scaler.transform(X))


def build():
    return WetlandFlux()
