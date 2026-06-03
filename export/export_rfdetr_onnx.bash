#!/bin/bash
set -e

echo "================================================================"
echo "          RF-DETR to ONNX Model Export Script"
echo "================================================================"

MODEL_TYPE="small"
if [ ! -z "$1" ]; then
    MODEL_TYPE="$1"
fi

echo ""
echo "[Export] Exporting RF-DETR ($MODEL_TYPE) to ONNX via extra/export_onnx.py..."
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
python3 "$SCRIPT_DIR/../extra/export_rfdetr_onnx.py" "$MODEL_TYPE"

ONNX_FILE="build/output/rfdetr_${MODEL_TYPE}.onnx"

if [ ! -f "$ONNX_FILE" ]; then
    echo "[Error] $ONNX_FILE not found. Python export failed."
    exit 1
fi

echo ""
echo "================================================================"
echo " [Success] $ONNX_FILE successfully created!"
echo " Copy this file to your target device to compile the TRT Engine."
echo "================================================================"
