#!/bin/bash
set -e

echo "================================================================"
echo "    RT-DETR to TensorRT 10.X Engine Export Script"
echo "================================================================"

MODEL_TYPE="small"
if [ ! -z "$1" ]; then
    MODEL_TYPE="$1"
fi

# Step 1: Export the ONNX model
echo ""
echo "[Step 1] Exporting RF-DETR ($MODEL_TYPE) to ONNX via extra/export_onnx.py..."
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
python3 "$SCRIPT_DIR/../extra/export_onnx.py" "$MODEL_TYPE"

# Ensure ONNX file was generated
ONNX_FILE="build/output/rfdetr_${MODEL_TYPE}.onnx"
ENGINE_FILE="build/output/rfdetr_${MODEL_TYPE}.engine"

if [ ! -f "$ONNX_FILE" ]; then
    echo "[Error] $ONNX_FILE not found. Python export failed."
    exit 1
fi

# Step 2: Compile the TensorRT Engine using trtexec
echo ""
echo "[Step 2] Compiling TensorRT Engine from ONNX..."

trtexec --onnx="$ONNX_FILE" \
        --saveEngine="$ENGINE_FILE" \
        --fp16

echo ""
echo "================================================================"
echo " [Success] $ENGINE_FILE successfully created!"
echo " You can now run your C++ inference pipeline."
echo "================================================================"
