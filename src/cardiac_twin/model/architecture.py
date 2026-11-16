"""CNN 1D per beat + BiLSTM over K beats + additive attention (ARQUITETURA §4, D-08)."""

from __future__ import annotations

import keras
import numpy as np
from keras import KerasTensor, layers, ops

from cardiac_twin.config import Config, ModelConfig

ATTENTION_LAYER = "attention"


def _keys_and_values(inputs):
    return tuple(inputs) if isinstance(inputs, (list, tuple)) else (inputs, inputs)


@keras.saving.register_keras_serializable(package="cardiac_twin")
class AdditiveAttention(layers.Layer):
    """Bahdanau-style attention pooling: e_t = vᵀ tanh(W k_t + b), α = softmax(e), context = Σ α_t h_t.

    Input is h (keys = values) or [keys, values]. Returns (context, α); α has one weight per beat
    of the sequence and sums to 1.
    """

    def __init__(self, units: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape) -> None:
        keys_shape = input_shape[0] if isinstance(input_shape[0], (list, tuple)) else input_shape
        dim = keys_shape[-1]
        self.w = self.add_weight(name="w", shape=(dim, self.units), initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(self.units,), initializer="zeros")
        self.v = self.add_weight(name="v", shape=(self.units, 1), initializer="glorot_uniform")

    def call(self, inputs):
        keys, values = _keys_and_values(inputs)
        scores = ops.matmul(ops.tanh(ops.matmul(keys, self.w) + self.b), self.v)  # (batch, K, 1)
        alpha = ops.softmax(scores, axis=1)
        context = ops.sum(alpha * values, axis=1)
        return context, ops.squeeze(alpha, axis=-1)

    def compute_output_shape(self, input_shape):
        values_shape = input_shape[1] if isinstance(input_shape[0], (list, tuple)) else input_shape
        return (values_shape[0], values_shape[-1]), (values_shape[0], values_shape[1])

    def get_config(self) -> dict:
        return {**super().get_config(), "units": self.units}


def _beat_encoder(cfg: Config) -> keras.Sequential:
    m = cfg.model
    n = cfg.segment.pre_samples + cfg.segment.post_samples
    blocks: list[layers.Layer] = [layers.Input((n, len(m.beat_channels)))]
    for i, (filters, kernel) in enumerate(zip(m.cnn_filters, m.cnn_kernels, strict=True)):
        blocks += [
            layers.Conv1D(filters, kernel, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
        ]
        last = i == len(m.cnn_filters) - 1
        blocks.append(layers.GlobalAveragePooling1D() if last else layers.MaxPooling1D(2))
    return keras.Sequential(blocks, name="cnn_encoder")


def _attention_inputs(m: ModelConfig, beat: KerasTensor, seq: KerasTensor):
    """`encoder`: scores from each beat alone, values from the BiLSTM (D-31). `lstm`: both from the BiLSTM.

    A BiLSTM output already mixes all K beats, so with `lstm` the weights need not point at the beat
    that drove the class: the trained model put ~97 % on i+1 (D-29).
    """
    if m.attention_input == "encoder":
        return [beat, seq]
    if m.attention_input == "lstm":
        return seq
    raise ValueError(f"unknown attention_input {m.attention_input!r}")


def build_model(cfg: Config, rr_mean: np.ndarray, rr_variance: np.ndarray) -> keras.Model:
    """Training model: inputs {beats (K, 256, channels), rr (K, n_rr)} → class probabilities.

    `rr_mean`/`rr_variance` come from DS1-train and are stored in the model (no external state).
    """
    m = cfg.model
    k = m.context_beats
    n = cfg.segment.pre_samples + cfg.segment.post_samples
    beats = layers.Input((k, n, len(m.beat_channels)), name="beats")
    rr = layers.Input((k, len(m.rr_features)), name="rr")

    z = layers.TimeDistributed(_beat_encoder(cfg), name="beat_encoder")(beats)
    r = layers.Normalization(mean=rr_mean, variance=rr_variance, name="rr_norm")(rr)
    h = layers.Concatenate(name="beat_and_rr")([z, r])
    seq = layers.Bidirectional(layers.LSTM(m.lstm_units, return_sequences=True), name="bilstm")(h)
    context, _ = AdditiveAttention(m.attention_units, name=ATTENTION_LAYER)(_attention_inputs(m, h, seq))
    x = layers.Dense(m.dense_units, activation="relu", name="dense")(context)
    x = layers.Dropout(m.dropout, name="dropout")(x)
    probs = layers.Dense(len(cfg.data.classes), activation="softmax", name="probs")(x)
    return keras.Model({"beats": beats, "rr": rr}, probs, name="cardiac_twin_classifier")


def build_inference_model(model: keras.Model) -> keras.Model:
    """Same weights, also exposing the attention weights over the K beats (RNF03)."""
    attention = model.get_layer(ATTENTION_LAYER).output[1]
    return keras.Model(model.input, [model.output, attention], name="cardiac_twin_inference")
