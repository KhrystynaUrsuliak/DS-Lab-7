"""Lab 7: neural network regression and classification."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_squared_error, r2_score, classification_report, accuracy_score,
    ConfusionMatrixDisplay,
)

FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide",
    "density", "pH", "sulphates", "alcohol",
]
CLASS_NAMES = ["Low", "Medium", "High"]


def load_data(red_path: str, white_path: str) -> pd.DataFrame:
    """Load both CSV datasets, validate their schema, and append the type."""
    frames = []
    expected = FEATURES + ["quality"]
    for path, sample_type in [(red_path, "red"), (white_path, "white")]:
        data = pd.read_csv(path, sep=None, engine="python")
        data.columns = data.columns.str.strip()
        missing = set(expected) - set(data.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        data = data[expected].apply(pd.to_numeric, errors="coerce")
        data = data.replace([np.inf, -np.inf], np.nan).dropna().copy()
        valid_quality = data["quality"].between(0, 10) & (data["quality"] % 1 == 0)
        data = data.loc[valid_quality].copy()
        if data.empty:
            raise ValueError(f"{path}: no valid complete records")
        data["quality"] = data["quality"].astype(int)
        data["type"] = sample_type
        frames.append(data)
    return pd.concat(frames, ignore_index=True)


def remove_outliers(df: pd.DataFrame, features: pd.Index) -> pd.DataFrame:
    """Apply simultaneous 1.5-IQR bounds to the selected features."""
    columns = list(features.columns) if isinstance(features, pd.DataFrame) else list(features)
    if not columns:
        return df.copy()
    values = df[columns]
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    mask = values.ge(q1 - 1.5 * iqr, axis="columns") & values.le(q3 + 1.5 * iqr, axis="columns")
    return df.loc[mask.all(axis=1)].copy()


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Fit StandardScaler on training features and transform both sets."""
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test)


def encode_categorical_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Use LabelEncoder for the sample type column."""
    encoded = data.copy()
    encoded["type"] = LabelEncoder().fit_transform(encoded["type"])
    return encoded


def prepare_regression_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate numerical predictors and original quality ratings."""
    return data.drop(columns=["quality", "type"]).copy(), data["quality"].copy()


def build_regression_model(input_dim: int) -> keras.Model:
    """Build a dense neural network with an unrestricted scalar output."""
    if input_dim < 1:
        raise ValueError("input_dim must be positive")
    keras.utils.set_random_seed(42)
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(input_dim, activation="relu"),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1),
    ], name="quality_regressor")
    model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mse"])
    return model


def train_regression_model(model: keras.Model, X_train: pd.DataFrame,
                           y_train: pd.Series, epochs: int = 50,
                           batch_size: int = 32) -> keras.callbacks.History:
    """Train with a 20 percent validation split."""
    return model.fit(np.asarray(X_train, dtype=np.float32),
                     np.asarray(y_train, dtype=np.float32).reshape(-1, 1),
                     epochs=epochs, batch_size=batch_size,
                     validation_split=0.2, verbose=1)


def evaluate_regression_model(model: keras.Model, X_test: pd.DataFrame,
                              y_test: pd.Series) -> dict[str, float]:
    """Calculate test-set mean squared error and coefficient of determination."""
    predictions = model.predict(np.asarray(X_test, dtype=np.float32), verbose=0).reshape(-1)
    return {"MSE": float(mean_squared_error(y_test, predictions)),
            "R2": float(r2_score(y_test, predictions))}


def prepare_classification_data(data: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Map quality 0–5, 6–7 and 8–10 to three one-hot encoded classes."""
    quality = data["quality"]
    if not quality.between(0, 10).all() or not (quality % 1 == 0).all():
        raise ValueError("Quality must contain integer ratings from 0 to 10")
    labels = np.select([quality <= 5, quality <= 7], [0, 1], default=2)
    X = data.drop(columns=["quality", "type"]).copy()
    y = keras.utils.to_categorical(labels, num_classes=3)
    return X, y


def build_classification_model(input_dim: int, num_classes: int) -> keras.Model:
    """Build a dense classifier with softmax class probabilities."""
    if input_dim < 1 or num_classes < 2:
        raise ValueError("Invalid input dimension or number of classes")
    keras.utils.set_random_seed(42)
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(input_dim, activation="relu"),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(num_classes, activation="softmax"),
    ], name="quality_classifier")
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def train_classification_model(model, X_train, y_train, epochs=50,
                               batch_size=32) -> keras.callbacks.History:
    """Train with categorical cross-entropy and a 20 percent validation split."""
    return model.fit(np.asarray(X_train, dtype=np.float32),
                     np.asarray(y_train, dtype=np.float32),
                     epochs=epochs, batch_size=batch_size,
                     validation_split=0.2, verbose=1)


def evaluate_classification_model(model: keras.Model, X_test: pd.DataFrame,
                                  y_test: pd.Series) -> dict[str, float | str]:
    """Decode one-hot labels and report accuracy, precision, recall and F1."""
    probabilities = model.predict(np.asarray(X_test, dtype=np.float32), verbose=0)
    predicted = np.argmax(probabilities, axis=1)
    truth = np.asarray(y_test)
    actual = np.argmax(truth, axis=1) if truth.ndim == 2 else truth
    n_classes = probabilities.shape[1]
    names = CLASS_NAMES if n_classes == 3 else [str(i) for i in range(n_classes)]
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "report": classification_report(actual, predicted, labels=list(range(n_classes)),
                                        target_names=names, zero_division=0),
    }


def plot_history(history, metric, title, output):
    """Save learning curves for training and validation."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ["loss", metric]):
        ax.plot(history.history[key], label="Training")
        ax.plot(history.history["val_" + key], label="Validation")
        ax.set(xlabel="Epoch", ylabel=key, title=key.upper())
        ax.legend()
        ax.grid(alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    return fig


def main(epochs: int = 50, show: bool = True):
    root = Path(__file__).resolve().parents[1]
    data = load_data(root / "winequality-red.csv", root / "winequality-white.csv")
    print(f"Original observations: {len(data)}")
    data = encode_categorical_variables(remove_outliers(data, FEATURES))
    print(f"Observations after IQR filtering: {len(data)}")

    X_reg, y_reg = prepare_regression_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42)
    X_train, X_test = scale_features(X_train, X_test)
    reg_model = build_regression_model(X_train.shape[1])
    reg_history = train_regression_model(reg_model, X_train, y_train, epochs=epochs)
    reg_results = evaluate_regression_model(reg_model, X_test, y_test)
    print("\nRegression results:")
    print(f"MSE: {reg_results['MSE']:.4f}")
    print(f"R2: {reg_results['R2']:.4f}")
    plot_history(reg_history, "mse", "Regression learning curves", root / "regression_history.png")
    predictions = reg_model.predict(X_test.astype(np.float32), verbose=0).ravel()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, predictions, alpha=0.35)
    lo, hi = min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())
    ax.plot([lo, hi], [lo, hi], "--", label="Perfect prediction")
    ax.set(xlabel="Actual quality", ylabel="Predicted quality", title="Regression test predictions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "regression_predictions.png", dpi=150)

    X_clf, y_clf = prepare_classification_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42,
        stratify=np.argmax(y_clf, axis=1))
    X_train, X_test = scale_features(X_train, X_test)
    clf_model = build_classification_model(X_train.shape[1], y_clf.shape[1])
    clf_history = train_classification_model(clf_model, X_train, y_train, epochs=epochs)
    clf_results = evaluate_classification_model(clf_model, X_test, y_test)
    print("\nClassification results:")
    print(f"Accuracy: {clf_results['accuracy']:.4f}")
    print(clf_results["report"])
    print(f"Majority-class baseline accuracy: {np.bincount(np.argmax(y_test, axis=1)).max()/len(y_test):.4f}")
    plot_history(clf_history, "accuracy", "Classification learning curves",
                 root / "classification_history.png")
    predicted = np.argmax(clf_model.predict(X_test.astype(np.float32), verbose=0), axis=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(np.argmax(y_test, axis=1), predicted,
                                            labels=[0, 1, 2], display_labels=CLASS_NAMES, ax=ax)
    ax.set_title("Classification confusion matrix")
    fig.tight_layout()
    fig.savefig(root / "confusion_matrix.png", dpi=150)
    if show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--no-show", action="store_true", help="Save plots without opening windows")
    args = parser.parse_args()
    main(epochs=args.epochs, show=not args.no_show)
