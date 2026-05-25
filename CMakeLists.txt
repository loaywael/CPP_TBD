cmake_minimum_required(VERSION 3.14 FATAL_ERROR)
project(TRT_Inference_Engine LANGUAGES CXX C)

# Set standard C++ language compliance
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable standard optimization and compilation safety flags
add_compile_options(-Wall -Wextra -Wpedantic -O3 -march=native)

# Locate CUDA installation
find_package(CUDA REQUIRED)
include_directories(${CUDA_INCLUDE_DIRS})

# Locate OpenCV library (incorporating DNN and Video I/O modules)
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio dnn)
include_directories(${OpenCV_INCLUDE_DIRS})

# Locate TensorRT Headers and Libraries
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    PATHS /usr/include /usr/local/cuda/include /usr/include/x86_64-linux-gnu
)
find_library(NVINFER_LIB nvinfer
    PATHS /usr/lib /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu
)
find_library(NVONNXPARSER_LIB nvonnxparser
    PATHS /usr/lib /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu
)

if(NOT TENSORRT_INCLUDE_DIR OR NOT NVINFER_LIB OR NOT NVONNXPARSER_LIB)
    message(FATAL_ERROR "TensorRT libraries (nvinfer, nvonnxparser) or headers (NvInfer.h) not found!")
endif()

include_directories(${TENSORRT_INCLUDE_DIR})

# Threading Library resolution (POSIX Threads)
find_package(Threads REQUIRED)

# Define pipeline executable targets
add_executable(trt_inference_pipeline
    main.cpp
    core/interfaces.cpp
    engine/trt_engine.cpp
    model/rf_detr_model.cpp
    plugins/rf_detr_preprocessor.cpp
    plugins/rf_detr_postprocessor.cpp
)

# Connect everything under target specifications
target_link_libraries(trt_inference_pipeline
    PRIVATE
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
    ${NVINFER_LIB}
    ${NVONNXPARSER_LIB}
    Threads::Threads
)

# Print configuration logs
message(STATUS "--------------------------------------------------------")
message(STATUS "  TRT_Inference_Engine Configuration Successful:")
message(STATUS "  - OpenCV Library Path:  ${OpenCV_DIR}")
message(STATUS "  - CUDA Header Path:     ${CUDA_INCLUDE_DIRS}")
message(STATUS "  - TensorRT Header Path: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "  - TensorRT Library:     ${NVINFER_LIB}")
message(STATUS "  - ONNX Parser Library:  ${NVONNXPARSER_LIB}")
message(STATUS "--------------------------------------------------------")
