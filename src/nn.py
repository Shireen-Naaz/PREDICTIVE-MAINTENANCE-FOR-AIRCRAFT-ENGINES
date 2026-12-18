"""Small Keras helpers shared by the deep-learning notebooks."""
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras


def fit(model, X_tr, y_tr, X_va, y_va, class_weight=None, epochs=40,
        batch_size=64, patience=8, verbose=0):
    """Train with early stopping on a validation set made of *held-out engines*."""
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                       restore_best_weights=True)
    return model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=epochs,
                     batch_size=batch_size, class_weight=class_weight,
                     callbacks=[es], shuffle=True, verbose=verbose)


def plot_history(history, metric="accuracy", title=""):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    for a, m in zip(ax, [metric, "loss"]):
        a.plot(history.history[m], label="train")
        a.plot(history.history["val_" + m], label="validation")
        a.set_xlabel("epoch"); a.set_ylabel(m); a.legend()
    fig.suptitle(title)
    plt.tight_layout(); plt.show()


def predict_binary(model, X, threshold=0.5):
    prob = model.predict(X, verbose=0).ravel()
    return (prob >= threshold).astype(int), prob


def predict_multiclass(model, X):
    prob = model.predict(X, verbose=0)
    return prob.argmax(axis=1), prob
