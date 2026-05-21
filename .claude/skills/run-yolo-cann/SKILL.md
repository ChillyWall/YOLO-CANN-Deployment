---
name: run-yolo-cann
description: Build, run, and test the YOLOv8n CANN inference app. Use when asked to run yolo-cann, start the inference, build the project, or test the model.
---

YOLOv8n CANN — Ascend NPU object detection. Drive it via
`.claude/skills/run-yolo-cann/driver.sh`.

All paths below are relative to repo root.

## Prerequisites

Requires an Ascend NPU (Atlas 200DK / 310B) with CANN toolkit installed.

```bash
# Verify the CANN toolkit is available
test -d "$HOME/Ascend/ascend-toolkit/latest" || \
    echo "CANN toolkit not found — this project requires Ascend hardware"
```

Build tools and libraries:

```bash
sudo apt-get install -y cmake ninja-build g++
```

The following are expected on the system: OpenCV, fmt, OpenMP. On a standard
CANN environment they are preinstalled alongside the toolkit.

## Build

```bash
cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_INSTALL_PREFIX=target \
    -DASCEND_CANN_PACKAGE_PATH="$HOME/Ascend/ascend-toolkit/latest"
cmake --build build -j$(nproc)
```

The build produces three artifacts:
- `build/acl_wrapper/libacl_wrapper.so`
- `build/YoloV8n/libyolov8n.so`
- `build/YoloV8n/test_yolo`

## Run (agent path)

The driver script builds, runs inference, verifies the output, and installs:

```bash
bash .claude/skills/run-yolo-cann/driver.sh
```

What it does:
1. Configures cmake (if not already done)
2. Builds the project
3. Runs `test_yolo` — loads the model, infers on `YoloV8n/images/image.png`, saves result
4. Verifies "Result saved" is in the output and the result image exists
5. Installs to `target/`

To run just the inference without rebuild:

```bash
cd build && ./YoloV8n/test_yolo
```

The result image is written to `YoloV8n/images/result.png`.

## Run (human path)

```bash
cd build && ./YoloV8n/test_yolo
# → runs inference, saves result.png, prints detection count, then exits.
```

## Test

There is no separate unit test suite. The executable `test_yolo` is the
integration test — it loads a real model, runs inference on real hardware,
and saves a labeled result image. Treat the driver script as the test.

## Gotchas

- **Build must run on the target device** — the Ascend NPU is required both
  at build time (for CANN headers/libs) and at runtime (for inference).
  Cross-compilation is not configured.
- **`ASCEND_CANN_PACKAGE_PATH` must be set at cmake time** — the cmake
  configure line above sets it explicitly; without it, `find_package(fmt)`
  and header resolution fail.
- **`result.png` overwrites silently** — each run clobbers the previous
  result; there is no versioning.
- **`always_rebuild: 0` in config.yml** means the model is loaded from the
  cached `.om` file. Set to `1` to force ONNX→OM conversion via `atc` on
  each run (slow, ~minutes).

## Troubleshooting

- **`aclrtMallocHost failed: 107002`**: ACL runtime not initialized, or
  device memory exhausted. Ensure the app is the only inference process
  using the NPU. Reboot the device if needed.
- **`No such file: models/yolov8n.om`**: The compiled model is missing.
  Set `always_rebuild: 1` in `YoloV8n/config/config.yml` and rebuild to
  trigger `atc` conversion from ONNX.
- **`libacllite.so: cannot open shared object file`**: The acllite library
  isn't in `LD_LIBRARY_PATH`. Add
  `$HOME/Ascend/ascend-toolkit/latest/aarch64-linux/thirdpart/lib` to
  `LD_LIBRARY_PATH`, or use the installed binary which has the RPATH set.
