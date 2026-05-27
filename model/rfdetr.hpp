#pragma once
#include "../core/interfaces.hpp"
#include <NvInfer.h>
#include <string>
#include <memory>
#include <vector>


namespace trt {

struct RFDetrOutputs {
    void* dets_buffer = nullptr;
    void* labels_buffer = nullptr;
};

class RFDetrModel : public IModel {
public:
    RFDetrModel();
    ~RFDetrModel() override;

    bool load(const std::string& engine_path) override;
    void* getInputBuffer() const override;
    void* getOutputBuffer() const override;
    bool infer(cudaStream_t stream = nullptr) override;

    int getInputWidth() const { return m_input_width; }
    int getInputHeight() const { return m_input_height; }
    int getMaxBoxes() const { return m_max_boxes; }
    int getNumClasses() const { return m_num_classes; }

private:
    void clear();
    bool allocateBuffers();

    class TrtLogger : public nvinfer1::ILogger {
    public:
        void log(Severity severity, const char* msg) noexcept override;
    } m_logger;

    std::unique_ptr<nvinfer1::IRuntime> m_runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> m_engine;
    std::unique_ptr<nvinfer1::IExecutionContext> m_context;

    void* m_input_buffer = nullptr;
    void* m_dets_buffer = nullptr;
    void* m_labels_buffer = nullptr;
    RFDetrOutputs m_outputs;
    
    std::string m_input_name;

    int m_input_width = 512;
    int m_input_height = 512;
    int m_max_boxes = 300;
    int m_num_classes = 91;
};

} // namespace trt
