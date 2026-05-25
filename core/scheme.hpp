#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace trt {

/**
 * @brief Representation of a single object detection result.
 */
struct Detection {
    cv::Rect2f bbox;
    float confidence;
    int class_id;
    std::string label;
    int64_t track_id = -1;
};

/**
 * @brief A container wrapping a CPU/GPU frame for streaming pipeline.
 */
struct Frame {
    cv::Mat image;
    int64_t frame_id = 0;
    int64_t timestamp_ms = 0;
    std::string stream_id;
};

} // namespace trt
