#pragma once
#include "../core/interfaces.hpp"
#include <NvInfer.h>
#include <string>
#include <memory>
#include <vector>

namespace trt {

class RFDetrModel : public IModel {
public:
    RFDetrModel();
    ~RFDetrModel() override;

    bool load(const std::string& engine_path) override;
    void* getInputBuffer() const override;
    void* getOutputBuffer() const override;
    bool infer(cudaStream_t stream = nullptr) override;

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
    void* m_output_buffer = nullptr;
    std::string m_input_name;
    std::string m_output_name;
};

} // namespace trt
