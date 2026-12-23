"""XGBoost for TiO2 kinetics, supplementary hyperparameter table."""
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


class TiO2Kinetics:
    def fit(self, X, y):
        self.model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                   XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                                                random_state=42, n_jobs=1))
        self.model.fit(X, y)
        self.parameter_count_ = 1 + len(self.model[-1].get_booster().trees_to_dataframe())
        return self

    def predict(self, X):
        return self.model.predict(X)


def build():
    return TiO2Kinetics()
