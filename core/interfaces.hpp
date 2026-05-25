#pragma once

#include "scheme.hpp"
#include <memory>
#include <vector>
#include <cuda_runtime_api.h>

namespace trt {

class IPreprocessor {
public:
    virtual ~IPreprocessor() = default;
    virtual bool process(const Frame& frame, void* device_buffer, cudaStream_t stream = nullptr) = 0;
};

class IPostprocessor {
public:
    virtual ~IPostprocessor() = default;
    virtual std::vector<Detection> process(const void* device_buffer, const cv::Size& orig_size, float conf_thresh, float nms_thresh) = 0;
};

class IModel {
public:
    virtual ~IModel() = default;
    virtual bool load(const std::string& engine_path) = 0;
    virtual void* getInputBuffer() const = 0;
    virtual void* getOutputBuffer() const = 0;
    virtual bool infer(cudaStream_t stream = nullptr) = 0;
};

class IEngine {
public:
    virtual ~IEngine() = default;
    virtual void registerModel(std::shared_ptr<IModel> model, 
                               std::shared_ptr<IPreprocessor> preprocessor, 
                               std::shared_ptr<IPostprocessor> postprocessor) = 0;
    virtual std::vector<Detection> runInference(const Frame& frame, float conf_thresh, float nms_thresh, cudaStream_t stream = nullptr) = 0;
};

} // namespace trt
