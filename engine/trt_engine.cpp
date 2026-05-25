#include "trt_engine.hpp"

namespace trt {

void TrtEngine::registerModel(std::shared_ptr<IModel> model, 
                              std::shared_ptr<IPreprocessor> preprocessor, 
                              std::shared_ptr<IPostprocessor> postprocessor) {
    m_model = model;
    m_preprocessor = preprocessor;
    m_postprocessor = postprocessor;
}

std::vector<Detection> TrtEngine::runInference(const Frame& frame, float conf_thresh, float nms_thresh, cudaStream_t stream) {
    std::vector<Detection> detections;
    if (!m_model || !m_preprocessor || !m_postprocessor || frame.image.empty()) return detections;

    if (!m_preprocessor->process(frame, m_model->getInputBuffer(), stream)) return detections;
    
    if (!m_model->infer(stream)) return detections;

    return m_postprocessor->process(m_model->getOutputBuffer(), frame.image.size(), conf_thresh, nms_thresh);
}

} // namespace trt
