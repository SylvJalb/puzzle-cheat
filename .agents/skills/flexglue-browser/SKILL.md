---
name: flexglue-browser
description: Integrate, optimize, or verify real FlexGlue inference and puzzle-piece geometry in browsers.
---

# FlexGlue browser pipeline

- Pin upstream release/commit and record source, model digests and licenses separately (MIT matcher/heads; DINOv3 backbone terms). Do not commit the binaries. Reproduce asset setup with verified downloads and respect model redistribution terms.
- Start with a real browser smoke test on the upstream sample, then test on puzzle images with rotated, scaled, perspective and ambiguous cases. Check ONNX graph operators, input shapes/ranges and corner-coordinate convention against upstream code. Probe WebGPU and WASM rather than inferring compatibility; distinguish browser execution from Python/Node. Quantization/export is build-time only and must be compared with the reference result before recommending it.
- Lazy-load assets, reuse ORT sessions and puzzle descriptors, isolate heavy work from rendering with a worker, and bound image size, job count, memory and lifetime. Keep user frames and tensors in-browser. Show real loading/error/retry states and unsupported-device information.
- Match foreground keypoints only, estimate and rank defensible pose hypotheses with geometric consistency, deduplicate and abstain if none is credible. Track resize, tile, crop, and mask coordinate transforms. Do not generate alternative candidates or confidence values merely to fill the UI.
- Record asset size, cold/warm inference, devices/backends tested, sample accuracy and limits. If the real browser pipeline cannot be verified, label the PR draft and name the exact blocker. A demo fixture is not FlexGlue evidence.
