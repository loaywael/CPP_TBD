#pragma once
#include "../core/interfaces.hpp"

namespace trt {

class RFDetrPostprocessor : public IPostprocessor {
public:
    RFDetrPostprocessor(int num_classes = 80, int max_boxes = 300, int target_width = 640, int target_height = 640);
    ~RFDetrPostprocessor() override = default;

    std::vector<Detection> process(const void* device_buffer, const cv::Size& orig_size, float conf_thresh, float nms_thresh) override;

private:
    int m_num_classes;
    int m_max_boxes;
    int m_target_width;
    int m_target_height;
};

} // namespace trt
