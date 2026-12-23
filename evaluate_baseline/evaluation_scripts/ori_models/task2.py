"""PLOS ONE doi:10.1371/journal.pone.0325234, Table 2 and §2.5."""
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor


class GuangdongEQI:
    def fit(self, X, y):
        self.scale = MinMaxScaler().fit(X)
        grid = dict(n_estimators=[50, 100, 150], learning_rate=[0.01, 0.05, 0.1],
                    max_depth=[3, 4, 5], subsample=[0.8, 1.0])
        search = GridSearchCV(XGBRegressor(n_jobs=1, random_state=42), grid,
                              cv=5, scoring="neg_mean_squared_error", n_jobs=1)
        self.model = search.fit(self.scale.transform(X), y).best_estimator_
        self.parameter_count_ = 1 + len(self.model.get_booster().trees_to_dataframe())
        return self

    def predict(self, X):
        return self.model.predict(self.scale.transform(X))


def build():
    return GuangdongEQI()
