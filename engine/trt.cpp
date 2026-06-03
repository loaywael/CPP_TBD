/**
 * @file trt.cpp
 * @brief Implementation of the TrtEngine execution wrapper targeting TensorRT 10.x exclusively.
 * 
 * Part of the TensorRT Inference Pipeline for RF-DETR.
 * 
 * @author Loay Wael (loaywael@github.com)
 * @date 2026
 * 
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 *     http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "trt.hpp"
#include <fstream>
#include <iostream>
#include <cmath>

namespace trt {

void TrtEngine::TrtLogger::log(Severity severity_level, const char* pc_msg) noexcept {
    if (severity_level <= Severity::kWARNING) {
        std::cout << "[TRT] " << pc_msg << std::endl;
    }
}

TrtEngine::TrtEngine() = default;

TrtEngine::~TrtEngine() {
    clear();
}

void TrtEngine::clear() {
    if (m_pv_input_buffer) {
        cudaFree(m_pv_input_buffer);
        m_pv_input_buffer = nullptr;
    }
    for (auto& pair : m_mapstrpv_output_buffers) {
        if (pair.second) {
            cudaFree(pair.second);
        }
    }
    m_mapstrpv_output_buffers.clear();

    m_uptr_context.reset();
    m_uptr_engine.reset();
    m_uptr_runtime.reset();
}

bool TrtEngine::load(const std::string& str_engine_path) {
    clear();
    std::ifstream file_engine(str_engine_path, std::ios::binary | std::ios::ate);
    if (!file_engine.is_open()) {
        std::cerr << "[TrtEngine] Error: Failed to open file: " << str_engine_path << std::endl;
        return false;
    }

    std::streamsize si64_size = file_engine.tellg();
    file_engine.seekg(0, std::ios::beg);
    std::vector<char> vchar_buffer(si64_size);
    if (!file_engine.read(vchar_buffer.data(), si64_size)) {
        std::cerr << "[TrtEngine] Error: Failed to read file: " << str_engine_path << std::endl;
        return false;
    }

    nvinfer1::IRuntime* runtime_raw = nvinfer1::createInferRuntime(m_logger);
    if (!runtime_raw) {
        std::cerr << "[TrtEngine] Error: Failed to create InferRuntime" << std::endl;
        return false;
    }
    m_uptr_runtime.reset(runtime_raw);
    
    nvinfer1::ICudaEngine* engine_raw = m_uptr_runtime->deserializeCudaEngine(vchar_buffer.data(), si64_size);
    if (!engine_raw) {
        std::cerr << "[TrtEngine] Error: Failed to deserialize CUDA engine. The engine might have been compiled with a different TensorRT version or on a mismatching GPU architecture." << std::endl;
        return false;
    }
    m_uptr_engine.reset(engine_raw);
    
    nvinfer1::IExecutionContext* context_raw = m_uptr_engine->createExecutionContext();
    if (!context_raw) {
        std::cerr << "[TrtEngine] Error: Failed to create ExecutionContext" << std::endl;
        return false;
    }
    m_uptr_context.reset(context_raw);

    if (!allocateBuffers()) {
        std::cerr << "[TrtEngine] Error: Failed to allocate input/output buffers" << std::endl;
        return false;
    }

    return true;
}

bool TrtEngine::allocateBuffers() {
    int si32_nb_io_tensors = m_uptr_engine->getNbIOTensors();
    for (int si32_idx = 0; si32_idx < si32_nb_io_tensors; ++si32_idx) {
        const char* pc_name = m_uptr_engine->getIOTensorName(si32_idx);
        nvinfer1::TensorIOMode io_mode = m_uptr_engine->getTensorIOMode(pc_name);
        nvinfer1::Dims dims = m_uptr_engine->getTensorShape(pc_name);
        
        size_t ui_elements = 1;
        for (int si32_d = 0; si32_d < dims.nbDims; ++si32_d) {
            ui_elements *= std::abs(dims.d[si32_d] > 0 ? dims.d[si32_d] : 1); 
        }

        size_t ui_bytes = ui_elements * sizeof(float); // Float32

        void* pv_dev_ptr = nullptr;
        cudaMalloc(&pv_dev_ptr, ui_bytes);
        m_uptr_context->setTensorAddress(pc_name, pv_dev_ptr);

        if (io_mode == nvinfer1::TensorIOMode::kINPUT) {
            m_str_input_name = pc_name;
            m_pv_input_buffer = pv_dev_ptr;
            if (dims.nbDims >= 4) {
                m_si32_input_height = dims.d[2];
                m_si32_input_width = dims.d[3];
            }
        } else {
            m_mapstrpv_output_buffers[pc_name] = pv_dev_ptr;
            std::string str_name(pc_name);
            if (str_name == "dets") {
                if (dims.nbDims >= 2) m_si32_max_boxes = dims.d[1];
            } else if (str_name == "labels") {
                if (dims.nbDims >= 3) m_si32_num_classes = dims.d[2];
            }
        }
    }
    return m_pv_input_buffer && !m_mapstrpv_output_buffers.empty();
}

void TrtEngine::registerPlugins(
    std::shared_ptr<IPreprocessor> shptr_preprocessor, 
    std::shared_ptr<IPostprocessor> shptr_postprocessor
) {
    m_shptr_preprocessor = shptr_preprocessor;
    m_shptr_postprocessor = shptr_postprocessor;
}

bool TrtEngine::infer(cudaStream_t stream) {
    if (!m_uptr_context) return false;
    return m_uptr_context->enqueueV3(stream);
}

std::vector<Detection> TrtEngine::runInference(const Frame& frame_input, cudaStream_t stream) {
    std::vector<Detection> vdet_detections;
    if (!m_shptr_preprocessor || !m_shptr_postprocessor || frame_input.mat_image.empty()) return vdet_detections;

    if (!m_shptr_preprocessor->process(frame_input, m_pv_input_buffer, stream)) return vdet_detections;
    
    if (!infer(stream)) return vdet_detections;

    return m_shptr_postprocessor->process(m_mapstrpv_output_buffers, frame_input.mat_image.size());
}

} // namespace trt
