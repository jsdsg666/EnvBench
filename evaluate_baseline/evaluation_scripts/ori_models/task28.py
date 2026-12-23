"""Direct 12 h MFC network. Architecture and optimizer match the published notebook."""
import numpy as np
from threadpoolctl import threadpool_limits


class MFC:
    def fit(self, X, y):
        x = np.asarray(X, dtype=np.float32)
        target = np.asarray(y, dtype=np.float32).ravel()
        rng = np.random.default_rng(42)
        dims = (x.shape[1], 96, 96, 64, 1)
        layers = []
        for n, p in zip(dims, dims[1:]):
            bound = np.sqrt(6 / (n + p))
            layers.extend([rng.uniform(-bound, bound, (n, p)).astype('f'), np.zeros(p, 'f')])
        self.layers = layers
        self.parameter_count_ = sum(w.size for w in layers)
        m = [np.zeros_like(w) for w in layers]
        v = [np.zeros_like(w) for w in layers]
        grad = [None] * len(layers)
        t = 0
        with threadpool_limits(limits=1):
            for _ in range(1970):
                for row in rng.permutation(len(x)):
                    a = [x[row]]
                    masks = []
                    for j, keep in zip((0, 2, 4), (0.9, 0.9, 0.6)):
                        z = a[-1] @ layers[j] + layers[j + 1]
                        mask = ((z > 0) & (rng.random(len(z)) < keep)).astype('f') / keep
                        a.append(z * mask)
                        masks.append(mask)
                    delta = 2 * (a[-1] @ layers[6] + layers[7] - target[row])
                    for k in (3, 2, 1, 0):
                        grad[2*k] = np.outer(a[k], delta)
                        grad[2*k+1] = delta
                        if k:
                            delta = (layers[2*k] @ delta) * masks[k-1]
                    t += 1
                    rate = 0.001 * (1 - 0.999 ** t) ** 0.5 / (1 - 0.9 ** t)
                    for i, w in enumerate(layers):
                        m[i] *= 0.9
                        m[i] += 0.1 * grad[i]
                        v[i] *= 0.999
                        v[i] += 0.001 * grad[i] ** 2
                        w -= rate * m[i] / (np.sqrt(v[i]) + 1e-7)
        return self

    def predict(self, X):
        h = np.asarray(X, dtype=np.float32)
        for j in (0, 2, 4):
            h = np.maximum(h @ self.layers[j] + self.layers[j+1], 0)
        return (h @ self.layers[6] + self.layers[7]).ravel()


def build():
    return MFC()
