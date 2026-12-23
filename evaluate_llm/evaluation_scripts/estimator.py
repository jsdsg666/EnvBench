"""Measure fitted state without constraining model construction."""
from math import log2


def parameter_count(model) -> int:
    m = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(m, "get_booster"):
        return 1 + sum(len(tree.splitlines()) for tree in m.get_booster().get_dump())
    if hasattr(m, "get_tree_leaf_counts"):
        return 1 + sum(int(n) + int(log2(n)) for n in m.get_tree_leaf_counts())
    if hasattr(m, "support_vectors_"):
        return m.support_vectors_.size + m.dual_coef_.size + 1
    if hasattr(m, "coefs_"):
        return sum(a.size for a in m.coefs_ + m.intercepts_)
    if hasattr(m, "coef_"):
        import numpy as np
        return int(np.size(m.coef_) + (np.size(m.intercept_) if getattr(m, "fit_intercept", False) else 0))
    if hasattr(m, "_fit_X"):
        return m._fit_X.size + m._y.size
    if hasattr(m, "tree_"):
        return m.tree_.node_count
    if hasattr(m, "_predictors"):
        return 1 + sum(tree.nodes.size for layer in m._predictors for tree in layer)
    if hasattr(m, "estimators_"):
        if hasattr(m.estimators_, "ravel"):
            return 1 + sum(t.tree_.node_count for t in m.estimators_.ravel())
        return sum(t.tree_.node_count for t in m.estimators_)
    if callable(getattr(m, "parameters", None)):
        return sum(p.numel() for p in m.parameters())
    if callable(getattr(m, "count_params", None)):
        return int(m.count_params())
    raise ValueError("Unknown estimator. Define count_parameters(model) for this fitted predictor.")
