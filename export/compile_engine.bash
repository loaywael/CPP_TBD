#!/bin/bash
set -e

echo "================================================================"
echo "         Generic ONNX to TensorRT Engine Compiler"
echo "================================================================"

if [ -z "$1" ]; then
    echo "[Error] No ONNX file provided!"
    echo "Usage: ./compile_engine.bash <path_to_onnx_file> [fp16|fp32|int8]"
    exit 1
fi

ONNX_FILE="$1"

if [ ! -f "$ONNX_FILE" ]; then
    echo "[Error] ONNX file not found: $ONNX_FILE"
    exit 1
fi

# Determine output engine path by replacing .onnx with .engine
ENGINE_FILE="${ONNX_FILE%.onnx}.engine"

# Precision mode: Default to fp16 for Jetson Nano B01 Maxwell architecture (essential for real-time performance)
PRECISION_FLAG="--fp16"
PRECISION_NAME="FP16 (Default)"

if [ "$2" == "fp32" ]; then
    PRECISION_FLAG=""
    PRECISION_NAME="FP32"
elif [ "$2" == "int8" ]; then
    PRECISION_FLAG="--int8"
    PRECISION_NAME="INT8"
    echo "[Warning] Jetson Nano (Maxwell GM20B) lacks hardware support for INT8 (DP4A instructions)."
    echo "          Using INT8 is not recommended on this target and may fail without a calibration table."
elif [ "$2" == "fp16" ]; then
    PRECISION_FLAG="--fp16"
    PRECISION_NAME="FP16"
fi

echo ""
echo "Compiling TensorRT Engine..."
echo "  -> Input ONNX:  $ONNX_FILE"
echo "  -> Output TRT:   $ENGINE_FILE"
echo "  -> Precision:    $PRECISION_NAME"
echo ""

# Locate the trtexec binary (checking standard Jetson path first, falling back to PATH)
TRTEXEC_BIN="trtexec"
if [ -f "/usr/src/tensorrt/bin/trtexec" ]; then
    TRTEXEC_BIN="/usr/src/tensorrt/bin/trtexec"
fi

# Limit workspace to 1024MB for the build-time OOM (Out Of Memory) crash 
$TRTEXEC_BIN --onnx="$ONNX_FILE" \
             --saveEngine="$ENGINE_FILE" \
             --workspace=2048 \
             $PRECISION_FLAG

echo ""
echo "================================================================"
echo " [Success] Engine successfully compiled!"
echo " Output path: $ENGINE_FILE"
echo "================================================================"
