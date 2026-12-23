from sklearn.tree import DecisionTreeRegressor


class EffluentTree(DecisionTreeRegressor):
    def fit(self, X, y):
        super().fit(X, y)
        self.parameter_count_ = self.tree_.node_count
        return self


def build():
    return EffluentTree(max_depth=6, random_state=42)
