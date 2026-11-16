"""BeatClassifier: the only entry point to the model for the rest of the system."""

from __future__ import annotations

from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from cardiac_twin.model.architecture import build_inference_model

MODEL_FILE = "model.keras"


class BeatClassifier:
    """Classify K-beat sequences: class of the center beat, its probabilities and the attention."""

    def __init__(self, model: keras.Model, classes: tuple[str, ...], batch_size: int) -> None:
        self._model = build_inference_model(model)
        self.classes = classes
        self.batch_size = batch_size
        k, n, channels = model.input["beats"].shape[1:]
        n_rr = model.input["rr"].shape[-1]
        self._call = tf.function(
            lambda beats, rr: self._model({"beats": beats, "rr": rr}, training=False),
            input_signature=[
                tf.TensorSpec((None, k, n, channels), tf.float32),
                tf.TensorSpec((None, k, n_rr), tf.float32),
            ],
        )
        self._call(tf.zeros((1, k, n, channels)), tf.zeros((1, k, n_rr)))
        rr_mean = np.asarray(model.get_layer("rr_norm").mean, dtype=np.float32).reshape(-1)
        self._relevance = tf.function(
            lambda beats, rr, cls: _gradient_relevance(self._model, beats, rr, cls, rr_mean),
            input_signature=[
                tf.TensorSpec((None, k, n, channels), tf.float32),
                tf.TensorSpec((None, k, n_rr), tf.float32),
                tf.TensorSpec((None,), tf.int32),
            ],
        )

    def relevance(self, beats: np.ndarray, rr: np.ndarray, cls: np.ndarray) -> np.ndarray:
        """Share of each context beat in the probability of class `cls` (m, K); each row sums to 1 (D-33).

        Unlike the attention weights, it measures how much each beat's own input moves the output.
        """
        beats, rr = _as_inputs(beats, rr)
        cls = np.asarray(cls, dtype=np.int32)
        if not len(beats):
            return np.empty((0, beats.shape[1]))
        b = self.batch_size
        parts = [
            np.asarray(self._relevance(beats[i : i + b], rr[i : i + b], cls[i : i + b]))
            for i in range(0, len(beats), b)
        ]
        return np.concatenate(parts)

    @classmethod
    def load(cls, run_dir: Path, classes: tuple[str, ...], batch_size: int) -> BeatClassifier:
        return cls(keras.models.load_model(run_dir / MODEL_FILE, compile=False), classes, batch_size)

    def predict(self, beats: np.ndarray, rr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """beats (m, K, 256[, channels]), rr (m, K, n_rr) → (class (m,), probs (m, C), attention (m, K)).

        The model runs as a compiled graph, traced once in __init__: one call per chunk is cheap in streaming.
        """
        beats, rr = _as_inputs(beats, rr)
        probs, attn = [], []
        for i in range(0, len(beats), self.batch_size):
            p, a = self._call(beats[i : i + self.batch_size], rr[i : i + self.batch_size])
            probs.append(np.asarray(p))
            attn.append(np.asarray(a))
        if not probs:
            k = beats.shape[1]
            return np.empty(0, np.int64), np.empty((0, len(self.classes))), np.empty((0, k))
        p = np.concatenate(probs)
        return p.argmax(axis=1), p, np.concatenate(attn)


def _as_inputs(beats: np.ndarray, rr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beats = np.asarray(beats, dtype=np.float32)
    if beats.ndim == 3:
        beats = beats[..., None]
    return beats, np.asarray(rr, dtype=np.float32)


def _gradient_relevance(model: keras.Model, beats, rr, cls, rr_mean: np.ndarray):
    """|gradient × input| of p(cls), summed over each beat's samples and RR features, then normalized.

    The RR input is taken relative to the training mean, so its product equals gradient × input of
    the normalized RR, on the same scale as the z-scored beat signal.
    """
    with tf.GradientTape() as tape:
        tape.watch([beats, rr])
        probs, _ = model({"beats": beats, "rr": rr}, training=False)
        target = tf.gather(probs, cls, axis=1, batch_dims=1)
    g_beats, g_rr = tape.gradient(target, [beats, rr])
    score = tf.reduce_sum(tf.abs(g_beats * beats), axis=[2, 3])
    score += tf.reduce_sum(tf.abs(g_rr * (rr - rr_mean)), axis=2)
    return score / tf.maximum(tf.reduce_sum(score, axis=1, keepdims=True), keras.config.epsilon())
