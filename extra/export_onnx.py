import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import subprocess
import shutil
from pathlib import Path


# Mock torch.cuda before rfdetr loads
try:
    import torch
    torch.cuda.is_available = lambda: False
    
    # Intercept any hardcoded .to("cuda") calls in rfdetr for both Modules and Tensors
    original_module_to = torch.nn.Module.to
    original_tensor_to = torch.Tensor.to
    
    def safe_module_to(self, *args, **kwargs):
        device_str = str(args[0]) if args else str(kwargs.get('device', ''))
        if 'cuda' in device_str:
            return self
        return original_module_to(self, *args, **kwargs)
        
    def safe_tensor_to(self, *args, **kwargs):
        device_str = str(args[0]) if args else str(kwargs.get('device', ''))
        if 'cuda' in device_str:
            return self
        return original_tensor_to(self, *args, **kwargs)
        
    torch.nn.Module.to = safe_module_to
    torch.Tensor.to = safe_tensor_to
except Exception:
    pass

def main():
    # Parse command line argument for model type
    model_type = "small"
    if len(sys.argv) > 1:
        model_type = sys.argv[1].lower()
        
    supported_models = ["nano", "small", "base", "large"]
    if model_type not in supported_models:
        print(f"[Error] Unsupported model type: '{model_type}'. Supported: {', '.join(supported_models)}")
        sys.exit(1)

    print("==================================================")
    print(f"      RF-DETR ({model_type.upper()}) Installation and ONNX Export        ")
    print("==================================================")

    print("\n[1/3] Installing rfdetr[onnx] and dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "rfdetr[onnx]", "supervision", "onnxsim"])

    print(f"\n[2/3] Downloading and loading RF-DETR {model_type.capitalize()} model...")
    # Import selected model
    if model_type == "nano":
        from rfdetr import RFDETRNano
        model = RFDETRNano()
    elif model_type == "small":
        from rfdetr import RFDETRSmall
        model = RFDETRSmall()
    elif model_type == "base":
        from rfdetr import RFDETRBase
        model = RFDETRBase()
    elif model_type == "large":
        from rfdetr import RFDETRLarge
        model = RFDETRLarge()
    
    print("\n[3/3] Exporting to ONNX...")
    # Export the model
    model.export()
    
    output_dir = Path("build/output")
    output_dir.mkdir(parents=True, exist_ok=True)
    target_file = output_dir / f"rfdetr_{model_type}.onnx"
    
    # The export() function typically saves the file to an output directory or current directory
    # Let's dynamically find the exported ONNX file and rename it
    onnx_files = list(Path(".").glob("*.onnx")) + list(Path("output").glob("*.onnx"))
    
    found_file = None
    for f in onnx_files:
        # Ignore our target file if it somehow already exists
        if f.name == target_file.name:
            continue
        # Find the RFDETR file
        if "RFDETR" in f.name or f.name.endswith(".onnx"):
            found_file = f
            break
            
    if found_file and found_file.exists():
        if target_file.exists():
            target_file.unlink()
        shutil.move(str(found_file), str(target_file))
        print(f"\n[Success] Model successfully exported to: {target_file.absolute()}")
    else:
        print("\n[Error] Failed to find the exported ONNX model. Please verify the rfdetr package output.")

if __name__ == "__main__":
    main()
