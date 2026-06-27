cmake_minimum_required(VERSION 3.10 FATAL_ERROR)
project(Jetson_Nano_TRT_Pipeline LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra -Wpedantic -O3 -march=native)
find_package(CUDA REQUIRED)
include_directories(${CUDA_INCLUDE_DIRS})

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio)
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

find_path(TENSORRT_INCLUDE_DIR NvInfer.h PATHS /usr/include /usr/include/aarch64-linux-gnu /usr/local/cuda/include)
find_library(NVINFER_LIB nvinfer PATHS /usr/lib /usr/lib/aarch64-linux-gnu /usr/local/cuda/lib64)
find_library(NVONNXPARSER_LIB nvonnxparser PATHS /usr/lib /usr/lib/aarch64-linux-gnu /usr/local/cuda/lib64)
find_library(NVINFER_PLUGIN_LIB nvinfer_plugin PATHS /usr/lib /usr/lib/aarch64-linux-gnu /usr/local/cuda/lib64)

if(NOT TENSORRT_INCLUDE_DIR OR NOT NVINFER_LIB OR NOT NVONNXPARSER_LIB OR NOT NVINFER_PLUGIN_LIB)
    message(FATAL_ERROR "TensorRT libraries not found!")
endif()

include_directories(${TENSORRT_INCLUDE_DIR})
find_package(Threads REQUIRED)

set(COMMON_SOURCES engine/trt.cpp plugins/preprocessor.cpp plugins/postprocessor.cpp utils/annotations.cpp utils/pipeline.cpp)

add_executable(trt_stream_pipeline main_stream.cpp ${COMMON_SOURCES})
target_link_libraries(trt_stream_pipeline PRIVATE ${OpenCV_LIBS} ${CUDA_LIBRARIES} ${NVINFER_LIB} ${NVONNXPARSER_LIB} ${NVINFER_PLUGIN_LIB} Threads::Threads)

add_executable(trt_video_pipeline main_video.cpp ${COMMON_SOURCES})
target_link_libraries(trt_video_pipeline PRIVATE ${OpenCV_LIBS} ${CUDA_LIBRARIES} ${NVINFER_LIB} ${NVONNXPARSER_LIB} ${NVINFER_PLUGIN_LIB} Threads::Threads)
