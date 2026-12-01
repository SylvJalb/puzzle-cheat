"""Generate the browser profile from the pinned FlexGlue checkpoint, entirely offline."""

import argparse
import hashlib
import json
import logging
import runpy
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper, numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

ROOT = Path(__file__).resolve().parents[1]
PIN = json.loads((ROOT / "models/flexglue.json").read_text())


def verify(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA256 de {path.name} : {digest}, attendu {expected}.")


def prepare_weights(graph):
    weights = {tensor.name: tensor for tensor in graph.initializer}
    transposes = []
    conv_weights = {}
    for node in graph.node:
        if node.op_type == "Transpose" and node.input[0] in weights:
            # The PyTorch matcher shares transposed constants across its two image branches.
            perm = next((attr.ints for attr in node.attribute if attr.name == "perm"), None)
            weight = numpy_helper.to_array(weights[node.input[0]]).transpose(perm)
            graph.initializer.append(numpy_helper.from_array(weight, node.output[0]))
            transposes.append(node)
        if node.op_type == "Conv" and node.input[1] not in conv_weights:
            name = node.input[1]
            weight = numpy_helper.to_array(weights[name])
            # Per-output-channel scaling preserves small filters next to high-amplitude filters.
            scale = np.maximum(abs(weight).max(axis=(1, 2, 3)) / 127, np.finfo(np.float32).tiny)
            quantized = np.rint(weight / scale[:, None, None, None]).clip(-127, 127).astype(np.int8)
            names = [name + suffix for suffix in (".int8", ".scale", ".zp")]
            for array, key in zip((quantized, scale, np.zeros(scale.shape, dtype=np.int8)), names):
                graph.initializer.append(numpy_helper.from_array(array, key))
            conv_weights[name] = helper.make_node("DequantizeLinear", names, [name], axis=0, name=name + ".dequant")
    for node in transposes:
        graph.node.remove(node)
    for index, node in enumerate(conv_weights.values()):
        graph.node.insert(index, node)
    used = {name for node in graph.node for name in node.input}
    for weight in list(graph.initializer):
        if weight.name not in used or weight.name in conv_weights:
            graph.initializer.remove(weight)


def compress(path, output):
    model = onnx.load(path)
    prepare_weights(model.graph)
    quantizer = MatMulNBitsQuantizer(model, bits=4, block_size=32, is_symmetric=True, accuracy_level=4,
                                    op_types_to_quantize=("MatMul",))
    quantizer.process()
    model = quantizer.model.model
    graph = model.graph
    # Exporter's source locations include local paths and are unnecessary for inference.
    for item in [model, graph, *graph.node, *graph.initializer, *graph.value_info, *graph.input, *graph.output]:
        item.ClearField("doc_string")
        item.ClearField("metadata_props")
    onnx.checker.check_model(model)
    onnx.save(model, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / ".qa/flexglue-upstream.tar.gz")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / ".flexglue/models/flexglue.pth")
    parser.add_argument("--output", type=Path, default=ROOT / ".qa/mobile")
    args = parser.parse_args()
    verify(args.archive, PIN["sourceSha256"])
    verify(args.checkpoint, PIN["checkpoint"]["sha256"])
    logging.disable(logging.INFO)
    ort.disable_telemetry_events()
    torch.manual_seed(0)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as work:
        work = Path(work)
        with tarfile.open(args.archive) as source:
            source.extractall(work, filter="data")
        upstream = work / ("FlexGlue-" + PIN["commit"])
        sys.path.insert(0, str(upstream))
        api = runpy.run_path(str(upstream / "onnx/export.py"))
        side = (PIN["browser"]["side"],) * 2
        depth = PIN["browser"]["layers"]
        checkpoint = str(args.checkpoint.resolve())
        for role in ("descriptor", "matcher"):
            fp32 = work / f"{role}.onnx"
            if role == "descriptor":
                module = api["DINOv3Descriptor"](weights=checkpoint, resize=side).eval()
                api["export_descriptor"](module, fp32, side, 18)
            else:
                module = api["FlexGlue"](weights=checkpoint, describe=False, mp=None, n_layers=depth).eval()
                if depth not in module.loaded_heads:
                    raise ValueError("La tête de correspondance demandée manque dans le checkpoint.")
                api["export_matcher"](module, fp32, side, 18, fused=False)
            del module
            output = work / f"flexglue_{role}.onnx"
            compress(fp32, output)
            verify(output, PIN["browser"][role]["sha256"])
            print(f"{output.name} vérifié ({PIN['browser'][role]['bytes']} octets).", flush=True)
        for role in ("descriptor", "matcher"):
            output = work / f"flexglue_{role}.onnx"
            output.replace(args.output / output.name)


if __name__ == "__main__":
    main()
