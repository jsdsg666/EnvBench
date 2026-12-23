"""Study Table 1, AdaBoost. Five-fold grid search restricted to nontest rows."""
from sklearn.ensemble import AdaBoostRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor


class NitrogenRate:
    def fit(self, X, y):
        reg = AdaBoostRegressor(estimator=DecisionTreeRegressor(), random_state=42)
        grid = {'n_estimators': [50, 100], 'estimator__max_depth': [3, 6, 9]}
        self.model = GridSearchCV(reg, grid, cv=5, scoring='r2', n_jobs=1).fit(X, y).best_estimator_
        self.parameter_count_ = sum(t.tree_.node_count + 1 for t in self.model.estimators_)
        return self

    def predict(self, X):
        return self.model.predict(X)


def build():
    return NitrogenRate()

