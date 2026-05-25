#include "rf_detr_model.hpp"
#include <fstream>
#include <iostream>
#include <cmath>

namespace trt {

void RFDetrModel::TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kWARNING) {
        std::cout << "[TRT] " << msg << std::endl;
    }
}

RFDetrModel::RFDetrModel() = default;

RFDetrModel::~RFDetrModel() {
    clear();
}

void RFDetrModel::clear() {
    if (m_input_buffer) cudaFree(m_input_buffer);
    if (m_output_buffer) cudaFree(m_output_buffer);
    m_input_buffer = nullptr;
    m_output_buffer = nullptr;
    m_context.reset();
    m_engine.reset();
    m_runtime.reset();
}

bool RFDetrModel::load(const std::string& engine_path) {
    clear();
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) return false;

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), size)) return false;

    m_runtime.reset(nvinfer1::createInferRuntime(m_logger));
    if (!m_runtime) return false;
    
    m_engine.reset(m_runtime->deserializeCudaEngine(buffer.data(), size));
    if (!m_engine) return false;
    
    m_context.reset(m_engine->createExecutionContext());
    if (!m_context) return false;

    return allocateBuffers();
}

bool RFDetrModel::allocateBuffers() {
    int nb_io_tensors = m_engine->getNbIOTensors();
    for (int i = 0; i < nb_io_tensors; ++i) {
        const char* name = m_engine->getIOTensorName(i);
        nvinfer1::TensorIOMode io_mode = m_engine->getTensorIOMode(name);
        nvinfer1::Dims dims = m_engine->getTensorShape(name);
        
        size_t elements = 1;
        for (int d = 0; d < dims.nbDims; ++d) {
            elements *= std::abs(dims.d[d] > 0 ? dims.d[d] : 1); 
        }

        size_t bytes = elements * sizeof(float); // Float32 for RF-DETR

        void* dev_ptr = nullptr;
        cudaMalloc(&dev_ptr, bytes);
        m_context->setTensorAddress(name, dev_ptr);

        if (io_mode == nvinfer1::TensorIOMode::kINPUT) {
            m_input_name = name;
            m_input_buffer = dev_ptr;
        } else {
            m_output_name = name;
            m_output_buffer = dev_ptr;
        }
    }
    return m_input_buffer && m_output_buffer;
}

void* RFDetrModel::getInputBuffer() const { return m_input_buffer; }
void* RFDetrModel::getOutputBuffer() const { return m_output_buffer; }

bool RFDetrModel::infer(cudaStream_t stream) {
    if (!m_context) return false;
    return m_context->enqueueV3(stream);
}

} // namespace trt
