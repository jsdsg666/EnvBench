from sklearn.linear_model import LinearRegression


class InflowOLS(LinearRegression):
    def fit(self, X, y):
        super().fit(X, y)
        self.parameter_count_ = int(self.coef_.size)
        return self


def build():
    return InflowOLS(fit_intercept=False)
