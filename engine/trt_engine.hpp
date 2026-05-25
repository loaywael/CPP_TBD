#pragma once
#include "../core/interfaces.hpp"

namespace trt {

class TrtEngine : public IEngine {
public:
    TrtEngine() = default;
    ~TrtEngine() override = default;

    void registerModel(std::shared_ptr<IModel> model, 
                       std::shared_ptr<IPreprocessor> preprocessor, 
                       std::shared_ptr<IPostprocessor> postprocessor) override;
                       
    std::vector<Detection> runInference(const Frame& frame, float conf_thresh, float nms_thresh, cudaStream_t stream = nullptr) override;

private:
    std::shared_ptr<IModel> m_model;
    std::shared_ptr<IPreprocessor> m_preprocessor;
    std::shared_ptr<IPostprocessor> m_postprocessor;
};

} // namespace trt
