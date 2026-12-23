import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor


class FlocculationGBR(GradientBoostingRegressor):
    def fit(self, X, y):
        # Yaseen et al., modeling workflow and Final Hyperparameters, GBR Combined.
        self.cluster_ = KMeans(n_clusters=3, random_state=200, n_init=100)
        cluster_id = self.cluster_.fit_predict(X)
        super().fit(np.column_stack((X, cluster_id)), y)
        self.parameter_count_ = (
            self.cluster_.cluster_centers_.size + 1
            + sum(tree.tree_.node_count for tree in self.estimators_[:, 0])
        )
        return self

    def predict(self, X):
        return super().predict(np.column_stack((X, self.cluster_.predict(X))))


def build():
    return FlocculationGBR(n_estimators=100, learning_rate=0.25, max_depth=4,
                            min_samples_split=5, min_samples_leaf=1, max_features="log2",
                            subsample=1.0, random_state=200, loss="squared_error")
