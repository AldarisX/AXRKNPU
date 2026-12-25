#!/usr/bin/env python3
"""Compile a tiny FP16 Conv for reverse-engineering reference only.

This is not part of the operator library build. It requires the local
RKNN-Toolkit2 and ONNX environment described in README.md.
"""

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

from rknn.api import RKNN


def unique_value(index):
    """A deterministic, FP16-exact value for index < 2048."""
    if index < 1024:
        return 0.5 + index / 2048.0
    return 1.0 + (index - 1024) / 1024.0


def make_conv(path, h, w, cin, cout, kernel, stride=1, pad=0, groups=1):
    hout = (h + 2 * pad - kernel) // stride + 1
    wout = (w + 2 * pad - kernel) // stride + 1
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, cin, h, w])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, cout, hout, wout])
    weight_count = cout * (cin // groups) * kernel * kernel
    weight = np.array([unique_value(i) for i in range(weight_count)],
                      dtype=np.float32).reshape(cout, cin // groups, kernel, kernel)
    initializers = [
        helper.make_tensor("weight", TensorProto.FLOAT, weight.shape,
                           weight.flatten().tolist())
    ]
    node = helper.make_node(
        "Conv", ["input", "weight"], ["output"],
        kernel_shape=[kernel, kernel], strides=[stride, stride],
        pads=[pad, pad, pad, pad], group=groups, dilations=[1, 1])
    graph = helper.make_graph([node], "tiny_conv", [x], [y], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    if len(sys.argv) != 10:
        raise SystemExit(
            "usage: make_conv.py tag H W Cin Cout K stride pad groups")
    tag = sys.argv[1]
    h, w, cin, cout, kernel, stride, pad, groups = map(int, sys.argv[2:10])
    onnx_path = f"/tmp/{tag}.onnx"
    rknn_path = f"/tmp/{tag}.rknn"
    make_conv(onnx_path, h, w, cin, cout, kernel, stride, pad, groups)

    rknn = RKNN(verbose=False)
    if rknn.config(mean_values=None, std_values=None,
                   target_platform="rk3568", float_dtype="float16"):
        raise SystemExit("RKNN config failed")
    if rknn.load_onnx(model=onnx_path, inputs=["input"],
                      input_size_list=[[1, cin, h, w]]):
        raise SystemExit("ONNX load failed")
    if rknn.build(do_quantization=False):
        raise SystemExit("RKNN build failed")
    if rknn.export_rknn(rknn_path):
        raise SystemExit("RKNN export failed")
    rknn.release()
    print("wrote", rknn_path)


if __name__ == "__main__":
    main()
