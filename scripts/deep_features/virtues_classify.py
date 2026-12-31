"""Predict the annotated cell categories from the embeddings of virtues_embed.py, per normalisation option.

Usage: virtues_classify.py WORK_DIR
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 4


def fit(x, y):
    """Fit a regularised linear classifier."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, alpha=100)).fit(x, y)


def macro_f1(y, predicted):
    """Return the mean F1 of the categories."""
    return f1_score(y, predicted, average="macro")


def predict_fold(embeddings, y, train, test):
    """Predict `test`, per option: with a classifier trained on that option, and with one trained on "dataset"."""
    models = {name: fit(x[train], y[train]) for name, x in embeddings.items()}
    return {name: (models[name].predict(x[test]), models["dataset"].predict(x[test])) for name, x in embeddings.items()}


def compare_options(categories, options):
    """Print the score of each option, from cross validation."""
    y = categories.loc[options["ids"]].to_numpy()
    embeddings = {name: options[name] for name in options.files if name != "ids"}
    folds = [
        (repeat, train, test)
        for repeat in range(N_REPEATS)
        for train, test in StratifiedKFold(5, shuffle=True, random_state=repeat).split(y, y)
    ]
    results = Parallel(8)(delayed(predict_fold)(embeddings, y, train, test) for _, train, test in folds)
    for name in embeddings:
        predicted = np.empty((2, N_REPEATS, y.size), dtype=y.dtype)
        for (repeat, _, test), result in zip(folds, results, strict=True):
            predicted[:, repeat, test] = result[name]
        same, dataset = (np.mean([macro_f1(y, repeat) for repeat in kind]) for kind in predicted)
        print(f"{name:26s} macro-F1: trained on this option {same:.3f}, trained on 'dataset' {dataset:.3f}")


def compare_halves(categories, halves):
    """Train on one half and test on the other, and print the difference with its bootstrap interval."""
    y = [categories.loc[halves[f"ids{i}"]].to_numpy() for i in (0, 1)]
    rng = np.random.default_rng(0)
    for train, test in ((0, 1), (1, 0)):
        predicted = {
            name: fit(halves[f"{name}{train}"], y[train]).predict(halves[f"{name}{test}"])
            for name in ("dataset", "own")
        }
        differences = []
        for _ in range(300):
            sample = rng.integers(0, y[test].size, y[test].size)
            scores = [macro_f1(y[test][sample], predicted[name][sample]) for name in ("dataset", "own")]
            differences.append(scores[0] - scores[1])
        low, high = np.quantile(differences, [0.025, 0.975])
        scores = ", ".join(f"{name} {macro_f1(y[test], values):.3f}" for name, values in predicted.items())
        print(f"half {train} -> half {test}: {scores}; difference, 95% interval {low:+.3f} to {high:+.3f}")


if __name__ == "__main__":
    work = Path(sys.argv[1])
    cells = pd.read_parquet(work / "virtues/assets/example_dataset/metadata/cells.parquet")
    categories = cells.set_index("cell_id")["cell_category_regen"].astype(object)
    compare_options(categories, np.load(work / "options.npz"))
    compare_halves(categories, np.load(work / "halves.npz"))
