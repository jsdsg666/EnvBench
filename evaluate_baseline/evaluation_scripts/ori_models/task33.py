from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor


class SuperLearner(StackingRegressor):
    def fit(self, X, y):
        super().fit(X, y)
        xgb, gbr, rf = self.estimators_
        self.parameter_count_ = (
            1 + sum(len(t.splitlines()) for t in xgb.get_booster().get_dump())
            + 1 + sum(t.tree_.node_count for t in gbr.estimators_[:, 0])
            + sum(t.tree_.node_count for t in rf.estimators_)
            + self.final_estimator_.coef_.size + 1
        )
        return self


def build():
    # Albaba et al. (2025), Fig. 2 and Table 2. XGBoost has no min_samples_split.
    models = [
        ("xgb", XGBRegressor(n_estimators=100, learning_rate=0.85, max_depth=6,
                             subsample=0.85, reg_lambda=1, reg_alpha=0, gamma=0,
                             n_jobs=1, random_state=42)),
        ("gbr", GradientBoostingRegressor(n_estimators=600, learning_rate=0.35,
                                          max_depth=3, max_features=15, subsample=0.7,
                                          min_samples_leaf=1, min_samples_split=2,
                                          random_state=8)),
        ("rf", RandomForestRegressor(n_estimators=100, max_depth=15, max_features=14,
                                     min_samples_leaf=1, min_samples_split=2,
                                     n_jobs=1, random_state=8)),
    ]
    return SuperLearner(models, final_estimator=LinearRegression(), cv=5, n_jobs=1)
