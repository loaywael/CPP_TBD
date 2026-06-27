/**
 * @file postprocessor.hpp
 * @brief YOLO11 Postprocessor component executing bounding box rescaling and Non-Maximum Suppression for Jetson Nano B01.
 * 
 * Postprocessor of the TensorRT Inference Pipeline for YOLO11.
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


class YoloPostprocessor : public IPostprocessor {
public:
    YoloPostprocessor(int si32_num_classes = 80, int si32_max_boxes = 8400, int si32_target_width = 640, int si32_target_height = 640, float fp32_conf_thresh = 0.25f, float fp32_nms_thresh = 0.45f);
    ~YoloPostprocessor() override = default;
    std::vector<Detection> process(const std::map<std::string, void*>& mapstrpv_device_buffers, const cv::Size& size_orig) override;

private:
    int m_si32_num_classes;
    int m_si32_max_boxes;
    int m_si32_target_width;
    int m_si32_target_height;
    float m_fp32_conf_thresh;
    float m_fp32_nms_thresh;

    std::vector<float> fetchOutputTensor(const std::map<std::string, void*>& mapstrpv_device_buffers) const;
    void parseDetections(const std::vector<float>& vfp32_host_output, const cv::Size& size_orig, 
                         std::vector<cv::Rect>& vrect_bboxes, std::vector<float>& vfp32_confidences, std::vector<int>& vsi32_class_ids) const;
    std::vector<Detection> applyNMS(const std::vector<cv::Rect>& vrect_bboxes, const std::vector<float>& vfp32_confidences, const std::vector<int>& vsi32_class_ids) const;

    void calculateScaleParameters(const cv::Size& size_orig, float& fp32_ratio, float& fp32_pad_w, float& fp32_pad_h) const;
    void findBestClass(const std::vector<float>& vfp32_host_output, int si32_box_idx, float& fp32_max_score, int& si32_best_class) const;
    cv::Rect rescaleBox(float fp32_cx, float fp32_cy, float fp32_w, float fp32_h, float fp32_ratio, float fp32_pad_w, float fp32_pad_h) const;
};

} // namespace trt
