"""Cefixime removal, LinearSVR with scaling fitted on development rows only."""
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR


class Cefixime:
    def fit(self, X, y):
        est = TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), LinearSVR(random_state=42, max_iter=30000)),
            transformer=StandardScaler())
        search = GridSearchCV(est, {"regressor__linearsvr__C": [0.1, 1., 10.],
                                   "regressor__linearsvr__epsilon": [0., 0.1, 0.2]},
                              scoring="neg_mean_squared_error", cv=5)
        self.model = search.fit(X, y).best_estimator_
        self.parameter_count_ = X.shape[1] + 1
        return self

    def predict(self, X):
        return self.model.predict(X)


def build():
    return Cefixime()
