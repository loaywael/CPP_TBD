# 🚀 High-Performance YOLO Edge Pipeline for Jetson Nano

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![C++](https://img.shields.io/badge/C%2B%2B-17-orange.svg)](https://en.cppreference.com/)
[![DeepStream](https://img.shields.io/badge/NVIDIA_DeepStream-6.0-green.svg)](https://developer.nvidia.com/deepstream-sdk)
[![TensorRT](https://img.shields.io/badge/NVIDIA_TensorRT-8.2-brightgreen.svg)](https://developer.nvidia.com/tensorrt)

A production-grade, highly optimized inference pipeline designed specifically for deploying **YOLO** object detection models on the highly constrained **NVIDIA Jetson Nano** edge architecture. 

To maximize the capabilities of the Nano's Maxwell GPU (128 CUDA Cores), this repository provides two distinct deployment methodologies:
1. **DeepStream RTSP Pipeline**: A fully hardware-accelerated 4-stream RTSP orchestration for real-time surveillance.
2. **C++ TensorRT Video Pipeline**: A highly customized, multi-threaded C++ engine for precise frame-by-frame processing and beautiful visual overlays.

---

## 🧩 Hardware Target & Architectural Constraints

Deploying modern YOLO models on the **Jetson Nano B01** requires deep optimization due to its specific architectural constraints. This pipeline was purposefully engineered to work around the following limitations:

* **Maxwell GPU Architecture:** The Nano utilizes an older Maxwell-based GPU (Compute Capability 5.3) containing only **128 CUDA Cores**. This pipeline heavily utilizes **FP16 (Half-Precision)** math, which is the absolute optimal capability of the board, saving critical memory bandwidth.
* **No Tensor Cores (No INT8 Support):** Unlike newer Jetson boards (Xavier/Orin), the Nano lacks physical Tensor Cores or DP4A instructions. Attempting INT8 quantization on this board silently falls back to FP32 ALUs, yielding zero performance gain while violently degrading accuracy. This pipeline strictly uses native FP16 TensorRT 8.2 engines.
* **Unified Memory Limit (4GB):** The CPU and GPU physically share the same 4GB of LPDDR4 memory. To prevent Out-Of-Memory (OOM) crashes, both the DeepStream and C++ pipelines are built using **Zero-Copy memory pointers**, keeping image data exclusively in the GPU address space without duplicating it to CPU RAM.

---

## 🐳 Docker Environment & Deployment Setup

Because the Jetson Nano relies heavily on specific NVIDIA L4T (Linux4Tegra) dependencies, it is **highly recommended** to run this pipeline entirely inside the official DeepStream container to prevent environment corruption and library mismatches.

### 1. Building and Launching the Containers
This repository utilizes a dual-container `docker-compose` strategy. Depending on which deployment method you wish to run, you can seamlessly spin up the precisely configured, isolated environment:
* **`deepstream` service:** Pre-configured with the DeepStream SDK (for Method 1).
* **`opencv-cuda` service:** Pre-configured with custom OpenCV CUDA bindings (for Method 2).

First, grant local X11 access so the containers can render video windows on your desktop:
```bash
xhost +
```

Then, use `docker-compose` to build and launch your desired environment in detached mode:
```bash
# To launch the DeepStream Pipeline environment:
docker-compose up -d deepstream

# OR, to launch the C++ TensorRT Pipeline environment:
docker-compose up -d opencv-cuda
```

### 2. Accessing the Interactive Environment
Once the container is running in the background, attach an interactive shell to execute your builds and inference:
```bash
# Attach to the DeepStream environment
docker exec -it deepstream_inference /bin/bash

# OR, attach to the C++ OpenCV environment
docker exec -it opencv_cuda_inference /bin/bash
```
*Note: Your local code directory is automatically mounted into `/workspace` inside both containers.*

### 3. Exporting the YOLO Engine
Before running either pipeline, you must convert your YOLO ONNX model to a TensorRT engine using `trtexec` inside the container:
```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=yolo11n.onnx \
  --saveEngine=output/yolo11n_fp16_bs4.engine \
  --fp16
```
*Note: Always use `--fp16` as detailed in the architectural constraints above.*

---

## 🎬 Method 1: DeepStream RTSP Multi-Camera Pipeline

<img src="demo/rtsp_streams.gif" width="100%" alt="DeepStream 4-Stream RTSP Demo">
<img src="demo/jtop.gif" width="100%" alt="Jetson Nano JTop Telemetry">

This methodology leverages NVIDIA's DeepStream SDK to completely bypass the CPU. It streams 4 concurrent RTSP camera feeds directly into the GPU's unified memory for zero-copy inference and rendering, achieving real-time performance on edge hardware.

### 🌟 DeepStream Features
* **Zero-Copy Memory Architecture:** Utilizes `nvbuf-memory-type=4` (Unified Memory) to ensure all frames and OSD metadata remain perfectly synchronized on the GPU, eliminating CPU-to-GPU transfer bottlenecks.
* **Intelligent Frame Skipping:** Configured with an IoU tracker and `interval=2` to maintain smooth 30 FPS visual output while running YOLO inference at a sustainable backend rate, perfectly matching the Nano's hardware limits.
* **Custom YOLO Parser:** Uses a compiled custom bounding-box parser (`libnvds_yoloparser.so`) to extract YOLO attributes seamlessly into the DeepStream metadata orchestration.
* **NMS Clustering:** Uses Cluster-Mode 2/3 (Non-Maximum Suppression) to preserve distinct class metadata and coloring, preventing bounding box homogenization.

### ⚙️ Setup & Execution

1. **Build the Custom YOLO Parser:**
   ```bash
   cd deepstream
   CUDA_VER=10.2 make -C nvdsinfer_custom_impl_Yolo
   ```

2. **Run the 4-Stream Pipeline:**
   ```bash
   deepstream-app -c ./deepstream_app_config.txt
   ```

---

## 🎬 Method 2: Custom C++ TensorRT Video Pipeline

<img src="demo/cpp_trt_demo.gif" width="100%" alt="C++ TensorRT Video Processing Demo (Placeholder)">

A custom, native C++ implementation built directly on top of the TensorRT 8.2 API. This pipeline is designed for granular control over pre/post-processing logic and premium visual rendering of local video files.

### 🏗️ C++ Pipeline Architecture

```mermaid
graph TD
    subgraph "Input Sources"
        RTSP["RTSP Stream / Local Camera"]
        VideoFile["Local Video File (MP4/AVI)"]
        Synth["Synthetic Frames Generator"]
    end

    subgraph "Orchestration Targets"
        StreamProc["trt_stream_pipeline (Multi-Threaded)"]
        VideoProc["trt_video_pipeline (Sequential)"]
    end

    subgraph "Thread Isolation (Streaming Mode)"
        CapThread["Capture Thread (SafeQueue Push)"]
        SafeQ[("SafeQueue (Max Size: 3, Drop-Oldest)")]
        InferThread["Inference Thread (SafeQueue Pop)"]
    end

    subgraph "Processing Pipeline"
        Prep["IPreprocessor (Letterbox Padding)"]
        TRT["IEngine (TensorRT 8.2 Context)"]
        Post["IPostprocessor (Sigmoid & NMS)"]
        Visual["Visual Annotation Engine (Sleek Overlays)"]
    end

    RTSP --> StreamProc
    Synth --> StreamProc
    VideoFile --> VideoProc

    StreamProc --> CapThread
    CapThread --> SafeQ
    SafeQ --> InferThread
    InferThread --> Prep

    VideoProc --> Prep

    Prep --> TRT
    TRT --> Post
    Post --> Visual
    Visual --> Output["Annotated Output File / Console Streams"]
```

### 🌟 C++ Pipeline Features
* **SOLID/DRY Architecture:** Clean abstraction of `IPreprocessor` and `IPostprocessor`, allowing plug-and-play swapping of different YOLO model versions without touching the core inference engine.
* **Multi-Threaded Execution:** Spawn-isolated capture and execution threads operating over a thread-safe `SafeQueue` with a **Drop-Oldest** congestion control policy to guarantee zero-latency frame handling.
* **Premium Aesthetic Overlays:** Employs sleek drop-shadow text overlays and handpicked, modern, high-contrast BGR palettes (Golden Amber, Royal Violet, Emerald Green) instead of standard harsh primary colors.
* **FP16 Optimized Engine:** Utilizes Half-Precision (FP16) mathematics to squeeze maximum memory bandwidth savings out of the Jetson Nano's hardware.

### ⚙️ Setup & Execution

1. **Compile the C++ Engine:**
   ```bash
   mkdir -p build && cd build
   cmake ..
   make -j$(nproc)
   ```

2. **Run the Sequential Video File Processor:**
   ```bash
   ./trt_video_pipeline <path_to_engine> <path_to_video>
   ```
   *Example:* `./trt_video_pipeline ../output/yolo11n_fp16_bs4.engine test.mp4`  
   *Outputs will be created under `output/` with premium annotations applied.*

---

## 📊 Hardware Benchmarks (Jetson Nano B01)

The following benchmarks demonstrate the inference speed of the YOLO11n model optimized for the Jetson Nano using TensorRT 8.2:

| Model Variant | Precision | Batch Size | End-to-End Latency | Max Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **YOLO11n** | FP16 | 1 | ~52.5 ms | ~13 FPS |
| **YOLO11n** | FP16 | 4 | ~48.6 ms / frame | ~15 FPS |

*Note: FP16 provides optimal memory bandwidth savings on the Nano's Maxwell architecture, while Batch Size 4 reduces memory transfer overhead.*

---

## 📦 Directory Structure

```
├── deepstream/          # DeepStream Hardware-Accelerated Pipeline
│   ├── deepstream_app_config.txt  # Main 4-stream RTSP orchestration
│   ├── config_infer_primary.txt   # TensorRT inference engine settings
│   └── nvinfer_yolo_parser.cpp    # Custom YOLO bounding box parser
├── core/                # C++ Pipeline: Interface abstractions
├── engine/              # C++ Pipeline: TensorRT 8.2 execution context
├── plugins/             # C++ Pipeline: OpenCV pre/post-processing logic
├── utils/               # C++ Pipeline: Thread-safe queues & annotations
├── main_stream.cpp      # C++ Pipeline: Multi-threaded RTSP entry point
├── main_video.cpp       # C++ Pipeline: Sequential video file entry point
├── CMakeLists.txt       # C++ Pipeline: Build system definition
└── README.md
```

---

## 🛠️ Technology Stack & Requirements

* **Hardware:** NVIDIA Jetson Nano B01 (Compute Capability 5.3)
* **Operating System:** Linux4Tegra (Ubuntu 18.04)
* **Inference SDK:** NVIDIA TensorRT **8.2**
* **Video SDK:** NVIDIA DeepStream **6.0+**
* **Graphics API/Compute:** CUDA Toolkit 10.2 / cuDNN 8.2
* **Visual Library:** OpenCV 4.x

---

## 🛡️ License

This project's codebase is open-source software licensed under the [Apache License, Version 2.0](LICENSE).

### 🎬 Demo Media License Exclusions
The sample video and detection demo media located within the repository are used strictly for non-commercial illustration and evaluation. They are subject to the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/))** license, and are excluded from the permissive Apache 2.0 software license.
