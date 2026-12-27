"""Export the app model for the browser demo.

One ONNX file gives the seven probabilities and the same Grad-CAM heatmap as the Flask app.
Weights are stored as 16-bit numbers to halve the download and turned back into 32-bit when loaded.

    pip install tensorflow-cpu==2.22.0 keras==3.15.1 tf2onnx onnx onnxruntime
    python scripts/export_web_model.py
"""
from pathlib import Path

import keras
import numpy as np
import onnx
import tensorflow as tf
import tf2onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models" / "dermaai_m07.keras"
TARGET = ROOT / "web_demo" / "dermaai_m07.onnx"


def build(model):
    for layer in model.layers:
        if isinstance(layer, keras.layers.Normalization):       # Store these as constants, not extra inputs
            layer.mean, layer.variance = np.asarray(layer.mean), np.asarray(layer.variance)
    features = keras.Model(model.input, model.get_layer("top_conv").output)
    norm, head = model.get_layer("top_bn"), model.get_layer("probabilities")
    gamma, beta, mean, variance = [w.numpy().astype("float32") for w in (
        norm.gamma, norm.beta, norm.moving_mean, norm.moving_variance)]
    kernel, bias = [w.astype("float32") for w in head.get_weights()]
    scale = gamma / np.sqrt(variance + norm.epsilon)

    @tf.function(input_signature=[tf.TensorSpec([1, 224, 224, 3], tf.float32, name="image")])
    def run(image):
        maps = features(image, training=False)                       # Last convolution, as in the app
        x = (maps - mean) * scale + beta
        gate = tf.sigmoid(x)
        p = tf.nn.softmax(tf.matmul(tf.reduce_mean(x * gate, axis=[1, 2]), kernel) + bias)
        # Grad-CAM for the top class, with the gradient written out so that no autodiff is needed
        top = tf.cast(tf.equal(p, tf.reduce_max(p, axis=1, keepdims=True)), tf.float32)
        d_logits = tf.reduce_sum(p * top, axis=1, keepdims=True) * (top - p)
        d_pooled = tf.matmul(d_logits, kernel, transpose_b=True)
        d_swish = gate + x * gate * (1.0 - gate)
        weights = d_pooled * scale * tf.reduce_mean(d_swish, axis=[1, 2])
        heat = tf.nn.relu(tf.reduce_sum(maps * weights[:, None, None, :], axis=-1))
        heat = heat / tf.maximum(tf.reduce_max(heat), 1e-20)
        return tf.identity(p, name="probabilities"), tf.identity(heat, name="heatmap")

    return run


def halve_weights(graph):
    casts, small = [], []
    for item in graph.initializer:
        if item.data_type != TensorProto.FLOAT or np.prod(item.dims) < 64:
            small.append(item)
            continue
        value = numpy_helper.to_array(item).astype(np.float16)
        small.append(numpy_helper.from_array(value, item.name + "_f16"))
        casts.append(helper.make_node("Cast", [item.name + "_f16"], [item.name], to=TensorProto.FLOAT))
    del graph.initializer[:]
    graph.initializer.extend(small)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)


if __name__ == "__main__":
    model = keras.models.load_model(SOURCE)
    proto, _ = tf2onnx.convert.from_function(build(model), input_signature=[
        tf.TensorSpec([1, 224, 224, 3], tf.float32, name="image")], opset=17)
    halve_weights(proto.graph)
    for output, name in zip(proto.graph.output, ["probabilities", "heatmap"]):
        proto.graph.node.append(helper.make_node("Identity", [output.name], [name]))
        output.name = name
    onnx.checker.check_model(proto)
    TARGET.parent.mkdir(exist_ok=True)
    onnx.save(proto, TARGET)
    print(TARGET.name, round(TARGET.stat().st_size / 1e6, 1), "MB", [o.name for o in proto.graph.output])
