cmake_minimum_required(VERSION 3.10 FATAL_ERROR)
project(TRTNN_Inference_Engine LANGUAGES CXX C)

# Set standard C++ language compliance
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable standard optimization and compilation safety flags
add_compile_options(-Wall -Wextra -Wpedantic -O3 -march=native)

# Locate CUDA installation
find_package(CUDA REQUIRED)
include_directories(${CUDA_INCLUDE_DIRS})

# Locate OpenCV library (incorporating core, Video I/O, and DNN modules)
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio dnn)
include_directories(${OpenCV_INCLUDE_DIRS})

# Add project root directory to the header search paths
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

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

# Common source files used by both executables
set(COMMON_SOURCES
    engine/trt.cpp
    plugins/preprocessor.cpp
    plugins/postprocessor.cpp
    utils/annotations.cpp
    utils/pipeline.cpp
)

# 1. Live streaming pipeline (RTSP, camera streams, synthetic feeds)
add_executable(trt_stream_pipeline
    main_stream.cpp
    ${COMMON_SOURCES}
)
target_link_libraries(trt_stream_pipeline
    PRIVATE
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
    ${NVINFER_LIB}
    ${NVONNXPARSER_LIB}
    Threads::Threads
)

# 2. Local video files & camera pipeline (sequential processing & file saving)
add_executable(trt_video_pipeline
    main_video.cpp
    ${COMMON_SOURCES}
)
target_link_libraries(trt_video_pipeline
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
