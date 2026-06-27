/**
 * @file postprocessor.hpp
 * @brief CenterNet Postprocessor component executing bounding box rescaling, sigmoid activations, and Non-Maximum Suppression.
 * 
 * Part of the TensorRT Inference Pipeline for CenterNet.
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
#include "../core/interfaces.hpp"

#include <algorithm>

namespace trt {


class CenterNetPostprocessor : public IPostprocessor {
public:
    CenterNetPostprocessor(int si32_num_classes = 80, int si32_target_width = 640, int si32_target_height = 640, float fp32_conf_thresh = 0.25f, float fp32_nms_thresh = 0.45f);
    ~CenterNetPostprocessor() override = default;
    std::vector<Detection> process(const std::map<std::string, void*>& mapstrpv_device_buffers, const cv::Size& size_orig) override;

private:
    int m_si32_num_classes;
    int m_si32_target_width;
    int m_si32_target_height;
    float m_fp32_conf_thresh;
    float m_fp32_nms_thresh;
    int m_si32_top_k;
};

class RFDetrPostprocessor : public IPostprocessor {
public:
    RFDetrPostprocessor(int si32_num_classes = 80, int si32_max_boxes = 300, int si32_target_width = 640, int si32_target_height = 640, float fp32_conf_thresh = 0.25f, float fp32_nms_thresh = 0.45f);
    ~RFDetrPostprocessor() override = default;
    std::vector<Detection> process(const std::map<std::string, void*>& mapstrpv_device_buffers, const cv::Size& size_orig) override;

private:
    int m_si32_num_classes;
    int m_si32_max_boxes;
    int m_si32_target_width;
    int m_si32_target_height;
    float m_fp32_conf_thresh;
    float m_fp32_nms_thresh;
};

} // namespace trt
