#pragma once
#include "../core/interfaces.hpp"


namespace trt {

class RFDetrPostprocessor : public IPostprocessor {
public:
    RFDetrPostprocessor(int num_classes = 80, int max_boxes = 300, int target_width = 640, int target_height = 640, float conf_thresh = 0.25f, float nms_thresh = 0.45f);
    ~RFDetrPostprocessor() override = default;

    std::vector<Detection> process(const void* device_buffer, const cv::Size& orig_size) override;

private:
    int m_num_classes;
    int m_max_boxes;
    int m_target_width;
    int m_target_height;
    float m_conf_thresh;
    float m_nms_thresh;
};

} // namespace trt
