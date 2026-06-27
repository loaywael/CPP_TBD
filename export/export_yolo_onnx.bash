#!/bin/bash
set -e

echo "================================================================"
echo "          YOLO to ONNX Model Export Script"
echo "================================================================"

MODEL_NAME="yolo11n"
if [ ! -z "$1" ]; then
    MODEL_NAME="$1"
fi

# Default parameters
IMGSZ=640
OPSET=13

echo ""
echo "[Export] Exporting YOLO ($MODEL_NAME) to ONNX with imgsz=$IMGSZ, opset=$OPSET..."
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
python3 "$SCRIPT_DIR/export_yolo_onnx.py" --model "$MODEL_NAME" --imgsz $IMGSZ --opset $OPSET

ONNX_FILE="build/output/${MODEL_NAME}.onnx"

if [ ! -f "$ONNX_FILE" ]; then
    echo "[Error] $ONNX_FILE not found. Python export failed."
    exit 1
fi

echo ""
echo "================================================================"
echo " [Success] $ONNX_FILE successfully created!"
echo " Copy this file to your target device to compile the TRT Engine."
echo "================================================================"
