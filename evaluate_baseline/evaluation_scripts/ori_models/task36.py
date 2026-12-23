"""BP as in Liu et al., Supplement S5. Training-only CV fixes unspecified regularization."""
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler


class AmmoniaBP:
    def fit(self, X, y):
        bp = MLPRegressor(hidden_layer_sizes=(10,), solver="lbfgs", max_iter=2000, random_state=42)
        regressor = TransformedTargetRegressor(regressor=bp, transformer=MinMaxScaler())
        net = make_pipeline(MinMaxScaler(), regressor)
        params = {"transformedtargetregressor__regressor__activation": ["tanh", "relu"],
                  "transformedtargetregressor__regressor__alpha": [0.01, 0.1, 1.0]}
        search = GridSearchCV(net, params, scoring="neg_mean_squared_error",
                              cv=KFold(5, shuffle=True, random_state=42), n_jobs=1)
        self.model = search.fit(X, y).best_estimator_
        fitted = self.model[-1].regressor_
        self.parameter_count_ = sum(a.size for a in fitted.coefs_ + fitted.intercepts_)
        return self

    def predict(self, X):
        return self.model.predict(X)


def build():
    return AmmoniaBP()
