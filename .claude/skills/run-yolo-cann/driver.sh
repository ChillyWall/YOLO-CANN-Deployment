#!/bin/bash
# Driver for yolo-cann — build and smoke-test YOLOv8n inference
# Run from the repo root:  bash .claude/skills/run-yolo-cann/driver.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
BUILD_DIR="$ROOT/build"

echo "=== Build ==="
if [ ! -f "$BUILD_DIR/build.ninja" ]; then
    cmake -S "$ROOT" -B "$BUILD_DIR" \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Debug \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DCMAKE_INSTALL_PREFIX="$ROOT/target" \
        -DASCEND_CANN_PACKAGE_PATH="$HOME/Ascend/ascend-toolkit/latest"
fi
cmake --build "$BUILD_DIR" -j"$(nproc)"

echo ""
echo "=== Run inference ==="
cd "$BUILD_DIR"
output=$(./YoloV8n/test_yolo 2>&1)
echo "$output"

echo ""
echo "=== Verify ==="
if echo "$output" | grep -q "Result saved to result.png"; then
    detections=$(echo "$output" | grep -oP '\d+(?= detection)' || echo "0")
    echo "PASS: Inference completed with $detections detection(s)"
else
    echo "FAIL: Inference did not complete successfully"
    exit 1
fi

# Check result image exists
RESULT_IMG="$ROOT/YoloV8n/images/result.png"
if [ -f "$RESULT_IMG" ]; then
    echo "PASS: Result image saved ($(stat --format=%s "$RESULT_IMG") bytes)"
else
    echo "WARN: Result image not found at $RESULT_IMG"
fi

echo ""
echo "=== Install ==="
cmake --install "$BUILD_DIR" --prefix "$ROOT/target"
echo "PASS: Installed to $ROOT/target"
