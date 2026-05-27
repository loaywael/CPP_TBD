#include "rfdetr.hpp"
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
    if (m_dets_buffer) cudaFree(m_dets_buffer);
    if (m_labels_buffer) cudaFree(m_labels_buffer);
    m_input_buffer = nullptr;
    m_dets_buffer = nullptr;
    m_labels_buffer = nullptr;
    m_outputs = RFDetrOutputs{};
    m_context.reset();
    m_engine.reset();
    m_runtime.reset();
}

bool RFDetrModel::load(const std::string& engine_path) {
    clear();
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[Model] Error: Failed to open file: " << engine_path << std::endl;
        return false;
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), size)) {
        std::cerr << "[Model] Error: Failed to read file: " << engine_path << std::endl;
        return false;
    }

    m_runtime.reset(nvinfer1::createInferRuntime(m_logger));
    if (!m_runtime) {
        std::cerr << "[Model] Error: Failed to create InferRuntime" << std::endl;
        return false;
    }
    
    m_engine.reset(m_runtime->deserializeCudaEngine(buffer.data(), size));
    if (!m_engine) {
        std::cerr << "[Model] Error: Failed to deserialize CUDA engine. The engine might have been compiled with a different TensorRT version or on a mismatching GPU architecture." << std::endl;
        return false;
    }
    
    m_context.reset(m_engine->createExecutionContext());
    if (!m_context) {
        std::cerr << "[Model] Error: Failed to create ExecutionContext" << std::endl;
        return false;
    }

    if (!allocateBuffers()) {
        std::cerr << "[Model] Error: Failed to allocate input/output buffers" << std::endl;
        return false;
    }

    return true;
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
            if (dims.nbDims >= 4) {
                m_input_height = dims.d[2];
                m_input_width = dims.d[3];
            }
        } else {
            std::string name_str(name);
            if (name_str == "dets") {
                m_dets_buffer = dev_ptr;
                m_outputs.dets_buffer = dev_ptr;
                if (dims.nbDims >= 2) {
                    m_max_boxes = dims.d[1];
                }
            } else if (name_str == "labels") {
                m_labels_buffer = dev_ptr;
                m_outputs.labels_buffer = dev_ptr;
                if (dims.nbDims >= 3) {
                    m_num_classes = dims.d[2];
                }
            }
        }
    }
    return m_input_buffer && m_dets_buffer && m_labels_buffer;
}

void* RFDetrModel::getInputBuffer() const { return m_input_buffer; }
void* RFDetrModel::getOutputBuffer() const { 
    return const_cast<void*>(static_cast<const void*>(&m_outputs)); 
}

bool RFDetrModel::infer(cudaStream_t stream) {
    if (!m_context) return false;
    return m_context->enqueueV3(stream);
}

} // namespace trt
