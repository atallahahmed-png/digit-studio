import pickle
import gzip
import os
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.datasets import get_data_home
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def load_mnist():
    try:
        return fetch_openml("mnist_784", version=1, return_X_y=True)
    except ValueError as error:
        if "md5 checksum" not in str(error):
            raise

        cache_path = os.path.join(
            get_data_home(),
            "openml",
            "openml.org",
            "data",
            "v1",
            "download",
            "52667",
            "mnist_784.arff.gz",
        )
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        if not os.path.isfile(cache_path):
            urllib.request.urlretrieve(
                "https://openml.org/data/v1/download/52667/mnist_784.arff",
                cache_path,
            )

        rows = []
        with gzip.open(cache_path, "rt", encoding="utf-8") as arff_file:
            in_data = False
            for line in arff_file:
                line = line.strip()
                if not in_data:
                    if line.upper() == "@DATA":
                        in_data = True
                    continue
                if line and not line.startswith("%"):
                    values = line.split(",")
                    if len(values) == 785:
                        rows.append(np.fromiter(values, dtype=np.float32, count=785))

        data = np.vstack(rows)
        return data[:, :-1], data[:, -1].astype(np.int64).astype(str)


X, y = load_mnist()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

clf = RandomForestClassifier(n_jobs=-1, random_state=42)

clf.fit(X_train, y_train)

print(clf.score(X_test,y_test))

with (Path(__file__).parent / "mnist_model.pkl").open("wb") as f:
    pickle.dump(clf,f)