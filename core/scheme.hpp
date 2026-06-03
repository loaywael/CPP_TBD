/**
 * @file scheme.hpp
 * @brief Common structures and schemas (Detection, Frame) for the inference pipeline.
 * 
 * Part of the TensorRT Inference Pipeline for RF-DETR.
 * 
 * @author Loay Wael (loaywael@github.com)
 * @date 2026
 * 
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 *     http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace trt {

/**
 * @brief Representation of a single object detection result.
 */
struct Detection {
    cv::Rect2f rect2f_bbox;
    float fp32_confidence;
    int si32_class_id;
    std::string str_label;
    int64_t si64_track_id = -1;
};

/**
 * @brief A container wrapping a CPU/GPU frame for streaming pipeline.
 */
struct Frame {
    cv::Mat mat_image;
    int64_t si64_frame_id = 0;
    int64_t si64_timestamp_ms = 0;
    std::string str_stream_id;
};

} // namespace trt
