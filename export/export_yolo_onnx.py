import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import argparse
import subprocess
import shutil
from pathlib import Path

def install_dependencies():
    """Ensure ultralytics and other export tools are installed."""
    print("\n[1/3] Checking and installing required dependencies (ultralytics, onnx, onnxsim)...")
    try:
        import ultralytics
        import onnx
        import onnxsim
        print("Dependencies already satisfied.")
    except ImportError:
        # Install without output cluttering
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "onnx", "onnxsim"])
        print("Dependencies successfully installed.")

def main():
    parser = argparse.ArgumentParser(description="Export YOLO Models (v8, v9, v10, 11, 26) to ONNX for Jetson TensorRT")
    parser.add_argument(
        "--model", 
        type=str, 
        default="yolo11n", 
        help="YOLO model version to export (e.g., yolov8n, yolov9t, yolov10n, yolo11n, yolo26n)"
    )
    parser.add_argument(
        "--imgsz", 
        type=int, 
        default=640, 
        help="Input image size (default: 640)"
    )
    parser.add_argument(
        "--opset", 
        type=int, 
        default=13, 
        help="ONNX Opset version (default: 13, recommended for TensorRT 8.2 on Jetson Nano)"
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="build/output", 
        help="Directory to save the exported ONNX model"
    )
    parser.add_argument(
        "--end2end", 
        action="store_true", 
        help="Keep NMS end-to-end head for models that support it (YOLOv10/YOLO26). Default is False to match C++ pipeline."
    )
    parser.add_argument(
        "--no-simplify", 
        action="store_true", 
        help="Disable ONNX simplification"
    )
    
    args = parser.parse_args()
    model_name = args.model.lower()
    
    # Simple validation of model version
    is_valid_yolo = any(x in model_name for x in ["yolov8", "yolov9", "yolov10", "yolo11", "yolo26", "yolov5"])
    if not is_valid_yolo:
        print(f"[Warning] Model name '{args.model}' doesn't match common YOLO patterns. Proceeding anyway.")

    # 1. Install dependencies if missing
    install_dependencies()
    
    # Import YOLO after pip installation checks
    from ultralytics import YOLO

    print("==================================================")
    # Extract clean model identifier for printing
    print(f"      YOLO ONNX Exporter: {model_name.upper()}         ")
    print("==================================================")

    # 2. Load PyTorch model (downloads weights if not found locally)
    # e.g., "yolo11n.pt" or "yolov8n.pt"
    pt_model_path = model_name if model_name.endswith(".pt") else f"{model_name}.pt"
    print(f"\n[2/3] Loading PyTorch model from '{pt_model_path}'...")
    try:
        model = YOLO(pt_model_path)
    except Exception as e:
        print(f"[Error] Failed to load YOLO model: {e}")
        sys.exit(1)

    # 3. Export model to ONNX
    print(f"\n[3/3] Exporting to ONNX (imgsz={args.imgsz}, opset={args.opset})...")
    
    # Construct export arguments
    export_kwargs = {
        "format": "onnx",
        "imgsz": args.imgsz,
        "opset": args.opset,
        "simplify": not args.no_simplify,
        "dynamic": False, # TRT works best with static shapes
        "batch": 4 # Hardcoded to precisely match 4 RTSP streams
    }
    
    # Handle end2end parameter for YOLOv10 and YOLO26
    # By default end2end is False, which outputs raw head shape (1, 4+num_classes, 8400)
    # matching the custom C++ YoloPostprocessor NMS logic.
    if "yolov10" in model_name or "yolo26" in model_name:
        export_kwargs["end2end"] = args.end2end
        print(f"End-to-End mode set to: {args.end2end}")

    try:
        # This will save the model in the current directory or next to the .pt file
        exported_path_str = model.export(**export_kwargs)
        exported_path = Path(exported_path_str)
    except Exception as e:
        print(f"[Error] Export failed: {e}")
        sys.exit(1)

    # 4. Move exported file to the final destination
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    final_filename = f"{model_name.replace('.pt', '')}.onnx"
    target_path = output_dir / final_filename

    if exported_path.exists():
        if target_path.exists():
            target_path.unlink()
        shutil.move(str(exported_path), str(target_path))
        print(f"\n[Success] Model successfully exported and saved to: {target_path.absolute()}")
        
        # Cleanup temporary files (.pt file if downloaded automatically in current working dir)
        # Note: We keep the .pt file if the user passed an absolute/relative path that is not in working dir
        local_pt = Path(pt_model_path)
        if local_pt.exists() and local_pt.parent == Path("."):
            print(f"Cleaning up temporary downloaded weights: {local_pt}")
            local_pt.unlink()
    else:
        print(f"\n[Error] Export finished but output file could not be found at expected path: {exported_path}")
        sys.exit(1)

if __name__ == "__main__":
    main()