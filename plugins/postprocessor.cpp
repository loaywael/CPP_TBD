/**
 * @file postprocessor.cpp
 * @brief YOLO11 Postprocessor component implementation containing box processing and custom NMS algorithms for Jetson Nano B01.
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

#include "postprocessor.hpp"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <queue>

namespace trt {

float computeIoU(const cv::Rect& rect_a, const cv::Rect& rect_b) {
    int si32_x1 = std::max(rect_a.x, rect_b.x);
    int si32_y1 = std::max(rect_a.y, rect_b.y);
    int si32_x2 = std::min(rect_a.x + rect_a.width, rect_b.x + rect_b.width);
    int si32_y2 = std::min(rect_a.y + rect_a.height, rect_b.y + rect_b.height);

    int si32_intersection_w = std::max(0, si32_x2 - si32_x1);
    int si32_intersection_h = std::max(0, si32_y2 - si32_y1);

    float fp32_intersection_area = static_cast<float>(si32_intersection_w * si32_intersection_h);
    float fp32_a_area = static_cast<float>(rect_a.width * rect_a.height);
    float fp32_b_area = static_cast<float>(rect_b.width * rect_b.height);
    float fp32_union_area = fp32_a_area + fp32_b_area - fp32_intersection_area;

    if (fp32_union_area <= 0) return 0.0f;

    float fp32_iou = fp32_intersection_area / fp32_union_area;
    return fp32_iou;
}

void boxNMS(
    const std::vector<cv::Rect>& vrect_boxes,
    const std::vector<float>& vfp32_scores,
    float fp32_conf_thresh,
    float fp32_iou_thresh,
    std::vector<int>& vsi32_keep
) {
    std::vector<std::pair<int, float>> vpair_candidates;
    for (size_t ui_idx = 0; ui_idx < vfp32_scores.size(); ui_idx++) {
        if (vfp32_scores[ui_idx] > fp32_conf_thresh) {
            vpair_candidates.push_back({static_cast<int>(ui_idx), vfp32_scores[ui_idx]});
        }
    }

    std::sort(vpair_candidates.begin(), vpair_candidates.end(), [](const auto& pair_a, const auto& pair_b){
        return pair_a.second > pair_b.second;
    });

    std::vector<bool> vb_suppress(vrect_boxes.size(), false);
    for (size_t ui_i = 0; ui_i < vpair_candidates.size(); ui_i++) {
        int si32_idx = vpair_candidates[ui_i].first;
        if (vb_suppress[si32_idx]) continue;
        vsi32_keep.push_back(si32_idx);
        for (size_t ui_j = ui_i + 1; ui_j < vpair_candidates.size(); ui_j++) {
            int si32_jdx = vpair_candidates[ui_j].first;
            if (computeIoU(vrect_boxes[si32_idx], vrect_boxes[si32_jdx]) > fp32_iou_thresh) {
                vb_suppress[si32_jdx] = true;
            }
        }
    }
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

YoloPostprocessor::YoloPostprocessor(
    int si32_num_classes, 
    int si32_max_boxes, 
    int si32_target_width, 
    int si32_target_height, 
    float fp32_conf_thresh, 
    float fp32_nms_thresh)
    : m_si32_num_classes(si32_num_classes), 
      m_si32_max_boxes(si32_max_boxes), 
      m_si32_target_width(si32_target_width), 
      m_si32_target_height(si32_target_height), 
      m_fp32_conf_thresh(fp32_conf_thresh), 
      m_fp32_nms_thresh(fp32_nms_thresh) {}

std::vector<Detection> YoloPostprocessor::process(const std::map<std::string, void*>& mapstrpv_device_buffers, const cv::Size& size_orig) {
    std::vector<Detection> vdet_detections;
    std::vector<float> vfp32_host_output = fetchOutputTensor(mapstrpv_device_buffers);
    if (vfp32_host_output.empty()) return vdet_detections;

    std::vector<cv::Rect> vrect_bboxes;
    std::vector<float> vfp32_confidences;
    std::vector<int> vsi32_class_ids;
    
    parseDetections(vfp32_host_output, size_orig, vrect_bboxes, vfp32_confidences, vsi32_class_ids);
    return applyNMS(vrect_bboxes, vfp32_confidences, vsi32_class_ids);
}

std::vector<float> YoloPostprocessor::fetchOutputTensor(const std::map<std::string, void*>& mapstrpv_device_buffers) const {
    auto output_it = mapstrpv_device_buffers.find("output0");
    if (output_it == mapstrpv_device_buffers.end() && mapstrpv_device_buffers.find("output") != mapstrpv_device_buffers.end()) {
        output_it = mapstrpv_device_buffers.find("output");
    }
    
    if (output_it == mapstrpv_device_buffers.end() || !output_it->second) {
        std::cerr << "[Postprocessor] Error: Missing YOLO output tensor ('output0' or 'output')" << std::endl;
        return {};
    }

    int si32_num_channels = m_si32_num_classes + 4;
    std::vector<float> vfp32_host_output(si32_num_channels * m_si32_max_boxes);
    cudaMemcpy(vfp32_host_output.data(), output_it->second, vfp32_host_output.size() * sizeof(float), cudaMemcpyDeviceToHost);
    return vfp32_host_output;
}

void YoloPostprocessor::calculateScaleParameters(const cv::Size& size_orig, float& fp32_ratio, float& fp32_pad_w, float& fp32_pad_h) const {
    fp32_ratio = std::min((float)m_si32_target_width / size_orig.width, (float)m_si32_target_height / size_orig.height);
    fp32_pad_w = (m_si32_target_width - size_orig.width * fp32_ratio) / 2.0f;
    fp32_pad_h = (m_si32_target_height - size_orig.height * fp32_ratio) / 2.0f;
}

void YoloPostprocessor::findBestClass(const std::vector<float>& vfp32_host_output, int si32_box_idx, float& fp32_max_score, int& si32_best_class) const {
    fp32_max_score = 0.0f;
    si32_best_class = -1;
    for (int si32_c = 0; si32_c < m_si32_num_classes; ++si32_c) {
        float fp32_score = vfp32_host_output[(4 + si32_c) * m_si32_max_boxes + si32_box_idx];
        if (fp32_score > fp32_max_score) {
            fp32_max_score = fp32_score;
            si32_best_class = si32_c;
        }
    }
}

cv::Rect YoloPostprocessor::rescaleBox(float fp32_cx, float fp32_cy, float fp32_w, float fp32_h, float fp32_ratio, float fp32_pad_w, float fp32_pad_h) const {
    float fp32_x1_padded = fp32_cx - fp32_w / 2.0f;
    float fp32_y1_padded = fp32_cy - fp32_h / 2.0f;
    
    float fp32_x1 = (fp32_x1_padded - fp32_pad_w) / fp32_ratio;
    float fp32_y1 = (fp32_y1_padded - fp32_pad_h) / fp32_ratio;
    float fp32_w_orig = fp32_w / fp32_ratio;
    float fp32_h_orig = fp32_h / fp32_ratio;

    return cv::Rect(std::round(fp32_x1), std::round(fp32_y1), std::round(fp32_w_orig), std::round(fp32_h_orig));
}

void YoloPostprocessor::parseDetections(const std::vector<float>& vfp32_host_output, const cv::Size& size_orig, std::vector<cv::Rect>& vrect_bboxes, std::vector<float>& vfp32_confidences, std::vector<int>& vsi32_class_ids) const {
    float fp32_ratio, fp32_pad_w, fp32_pad_h;
    calculateScaleParameters(size_orig, fp32_ratio, fp32_pad_w, fp32_pad_h);

    for (int si32_box_idx = 0; si32_box_idx < m_si32_max_boxes; ++si32_box_idx) {
        float fp32_max_score;
        int si32_best_class;
        findBestClass(vfp32_host_output, si32_box_idx, fp32_max_score, si32_best_class);

        if (fp32_max_score >= m_fp32_conf_thresh) {
            float fp32_cx = vfp32_host_output[0 * m_si32_max_boxes + si32_box_idx];
            float fp32_cy = vfp32_host_output[1 * m_si32_max_boxes + si32_box_idx];
            float fp32_w  = vfp32_host_output[2 * m_si32_max_boxes + si32_box_idx];
            float fp32_h  = vfp32_host_output[3 * m_si32_max_boxes + si32_box_idx];

            vrect_bboxes.push_back(rescaleBox(fp32_cx, fp32_cy, fp32_w, fp32_h, fp32_ratio, fp32_pad_w, fp32_pad_h));
            vfp32_confidences.push_back(fp32_max_score);
            vsi32_class_ids.push_back(si32_best_class);
        }
    }
}

std::vector<Detection> YoloPostprocessor::applyNMS(const std::vector<cv::Rect>& vrect_bboxes, const std::vector<float>& vfp32_confidences, const std::vector<int>& vsi32_class_ids) const {
    std::vector<Detection> vdet_detections;
    std::vector<int> vsi32_nms_indices;
    boxNMS(vrect_bboxes, vfp32_confidences, m_fp32_conf_thresh, m_fp32_nms_thresh, vsi32_nms_indices);

    for (int si32_idx : vsi32_nms_indices) {
        Detection det_obj;
        det_obj.rect2f_bbox = cv::Rect2f(vrect_bboxes[si32_idx].x, vrect_bboxes[si32_idx].y, vrect_bboxes[si32_idx].width, vrect_bboxes[si32_idx].height);
        det_obj.fp32_confidence = vfp32_confidences[si32_idx];
        det_obj.si32_class_id = vsi32_class_ids[si32_idx];
        det_obj.str_label = "Class " + std::to_string(det_obj.si32_class_id);
        vdet_detections.push_back(det_obj);
    }
    return vdet_detections;
}

} // namespace trt
