import sys
from pathlib import Path

import onnx


def shape(value):
    tensor = value.type.tensor_type
    return tensor.elem_type, tuple(dim.dim_param or dim.dim_value for dim in tensor.shape.dim)


def validate(path, inputs, outputs, max_bytes):
    if path.stat().st_size > max_bytes:
        raise ValueError(f"{path.name} dépasse la taille maximale.")
    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    if [(op.domain, op.version) for op in model.opset_import] != [("", 18)]:
        raise ValueError(f"{path.name} doit utiliser ONNX opset 18 sans opérateur externe.")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in graph.initializer):
        raise ValueError(f"{path.name} doit contenir tous ses poids.")
    if {value.name: shape(value) for value in graph.input} != inputs:
        raise ValueError(f"{path.name} doit être l’export FlexGlue à 256 pixels.")
    if {value.name: shape(value) for value in graph.output} != outputs:
        raise ValueError(f"{path.name} a des sorties inattendues.")


directory = Path(sys.argv[1])
fp32 = onnx.TensorProto.FLOAT
features = (fp32, (1, 256, 32, 32))
validate(directory / "flexglue_descriptor.onnx", {"image": (fp32, (1, 3, 256, 256))},
         {"features": features}, 380_000_000)
validate(directory / "flexglue_matcher.onnx", {
    "features0": features, "features1": features,
    "kpts0": (fp32, (1, "num_keypoints0", 2)), "kpts1": (fp32, (1, "num_keypoints1", 2)),
    "image_size0": (fp32, (1, 2)), "image_size1": (fp32, (1, 2)),
    "filter_threshold": (fp32, ()), "max_distance_px": (fp32, ()), "min_covisibility": (fp32, ()),
}, {
    "matches0": (onnx.TensorProto.INT64, (1, "num_keypoints0")),
    "mscores0": (fp32, (1, "num_keypoints0")), "covisibility_score": (fp32, (1,)),
}, 205_000_000)
