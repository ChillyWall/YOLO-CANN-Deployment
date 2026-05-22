# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

YOLOv8n object detection running on Huawei Ascend NPU (Atlas 200DK / 310B) via the CANN toolkit. Real-time camera inference with bounding box visualization.

## Build & Run

```bash
# Configure (once)
cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_INSTALL_PREFIX=target \
    -DASCEND_CANN_PACKAGE_PATH="$HOME/Ascend/ascend-toolkit/latest"

# Build
cmake --build build -j$(nproc)

# Run (camera-based inference loop, ESC to exit)
cd build && ./YoloV8n/test_yolo
```

A `compile_commands.json` symlink is at the repo root for IDE support.

The driver script at `.claude/skills/run-yolo-cann/driver.sh` automates the full build → run → verify → install cycle.

## Architecture

Three CMake subdirectories layered bottom-up:

**`acl_wrapper/`** — C++ wrapper around Huawei's `acllite` library (shared lib).
- `common.h` — `ACLModel` (RAII handle holding `AclLiteModel` + `AclLiteResource`), and compile-time tensor/channel-map specs (`TensorSpec`, `FloatArraySpec`, `ChannelMapSpec`) shared with the ONNX→OM→inference pipeline.
- `ModelBuilder` — loads pre-compiled `.om` files or converts ONNX→OM via the `atc` CLI, then loads.
- `Inference` — H2D copy → `AclLiteModel::Execute` → D2H copy. Tensors are bound by name via `set_tensor_address` before inference.
- `Processor.h` — compile-time image preprocessing: `LetterBox`, `ConvertHWC2CHWAndNormalize`, `DeLetterBox`. All dimensions/means/stds/ channel maps are template parameters, so preprocessing is resolved at compile time with no runtime overhead.

**`YoloV8n/`** — YOLOv8n model driver (shared lib + `test_yolo` executable).
- `YoloV8nCANN` owns an `ACLInference` instance. Constructor loads or builds the model, allocates host input/output buffers, binds them by tensor name, and reads COCO labels from `config/labels.yml`.
- `infer<InputImageSize>(cv::Mat)` → preprocess (LetterBox + normalize) → `ACLInference::infer()` → decode raw [84,8400] output → NMS → DeLetterBox.
- `test_yolo` opens a V4L2 camera via the `camera` module and runs the inference loop with `InputImageSize = TensorSpec<1280, 720>`.
- `YoloV8n/config/config.yml` sets `onnx_path`, `om_path`, and `always_rebuild` (set to 1 to force `atc` re-conversion).

**`camera/`** — V4L2 camera wrapper (static lib). Reads `camera_id` from its own `config/config.yml`, loads calibration from `config/calibration_result.yml`, and returns undistorted frames.

## Key constraints

- Requires physical Ascend NPU hardware — no emulation. Both build (for headers/libs) and run need the CANN toolkit installed at `$HOME/Ascend/ascend-toolkit/latest`.
- Dependencies: OpenCV, fmt, OpenMP, acllite. These ship with the CANN toolkit on Atlas devices.
- Model deployment path: ONNX → `atc` → `.om` (Ascend offline model). The `.om` file is architecture-specific (Ascend310B4) and not portable.
- The `test_yolo` binary is the integration test — there are no unit tests.
