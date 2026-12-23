"""Single-hidden-layer network trained by damped Levenberg–Marquardt updates."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


class RemovalANN:
    @staticmethod
    def forward(x, w, width):
        size = x.shape[1] * width
        hidden = np.tanh(x @ w[:size].reshape(x.shape[1], width))
        return hidden @ w[size:-1] + w[-1], hidden

    def fit(self, X, y):
        xt, xv, yt, yv = train_test_split(X, np.asarray(y).reshape(-1, 1),
                                         test_size=15/85, random_state=42)
        self.sx, self.sy = MinMaxScaler((-1, 1)), MinMaxScaler((-1, 1))
        x = np.c_[self.sx.fit_transform(xt), np.ones(len(xt))]
        v = np.c_[self.sx.transform(xv), np.ones(len(xv))]
        t = self.sy.fit_transform(yt).ravel()
        goal = self.sy.transform(yv).ravel()
        rng = np.random.default_rng(42)
        best = np.inf
        # Supplementary Fig. S5 shows the selected network with 3 hidden neurons.
        width = 3
        for _ in range(10):
            w = rng.normal(0, 0.35, (x.shape[1]+1)*width+1)
            mu, stale, local = 0.01, 0, np.inf
            for _ in range(200):
                p, h = self.forward(x, w, width)
                delta = (1-h*h) * w[-width-1:-1]
                jac = np.c_[(x[:, :, None] * delta[:, None, :]).reshape(len(x), -1),
                            h, np.ones(len(x))]
                resid = p - t
                trial = w - np.linalg.solve(jac.T @ jac + mu*np.eye(len(w)), jac.T @ resid)
                if np.linalg.norm(self.forward(x, trial, width)[0] - t) >= np.linalg.norm(resid):
                    mu *= 10
                    if mu > 1e10:
                        break
                    continue
                w, mu = trial, max(mu/10, 1e-9)
                val = np.mean((self.forward(v, w, width)[0]-goal)**2)
                if val < best:
                    best, self.w, self.width = val, w.copy(), width
                if val < local:
                    local, stale = val, 0
                else:
                    stale += 1
                    if stale == 10:  # Fig. 4c, validation minimum at epoch 8 and stop at 18.
                        break
        self.parameter_count_ = len(self.w)
        return self

    def predict(self, X):
        z = np.c_[self.sx.transform(X), np.ones(len(X))]
        pred = self.forward(z, self.w, self.width)[0]
        return self.sy.inverse_transform(pred[:, None]).ravel()


def build():
    return RemovalANN()
