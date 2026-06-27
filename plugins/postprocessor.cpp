/**
 * @file postprocessor.cpp
 * @brief CenterNet Postprocessor component implementation containing box processing and custom NMS algorithms.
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
    std::vector<cv::Rect>& vrect_boxes,
    std::vector<float>& vfp32_scores,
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

CenterNetPostprocessor::CenterNetPostprocessor(
    int si32_num_classes, 
    int si32_target_width, 
    int si32_target_height, 
    float fp32_conf_thresh, 
    float fp32_nms_thresh)
    : m_si32_num_classes(si32_num_classes), 
      m_si32_target_width(si32_target_width), 
      m_si32_target_height(si32_target_height), 
      m_fp32_conf_thresh(fp32_conf_thresh), 
      m_fp32_nms_thresh(fp32_nms_thresh),
      m_si32_top_k(100) {}

std::vector<Detection> CenterNetPostprocessor::process(const std::map<std::string, void*>& mapstrpv_device_buffers, const cv::Size& size_orig) {
    std::vector<Detection> vdet_detections;
    
    auto heatmap_it = mapstrpv_device_buffers.find("heatmap");
    auto wh_it = mapstrpv_device_buffers.find("wh");
    auto offset_it = mapstrpv_device_buffers.find("offset");
    auto quality_it = mapstrpv_device_buffers.find("quality");
    
    if (heatmap_it == mapstrpv_device_buffers.end() || wh_it == mapstrpv_device_buffers.end() ||
        offset_it == mapstrpv_device_buffers.end() || quality_it == mapstrpv_device_buffers.end()) {
        std::cerr << "[Postprocessor] Error: Missing one or more required tensors (heatmap, wh, offset, quality)" << std::endl;
        return vdet_detections;
    }
    
    int si32_down_ratio = 4;
    int si32_H = m_si32_target_height / si32_down_ratio;
    int si32_W = m_si32_target_width / si32_down_ratio;
    int si32_spatial_size = si32_H * si32_W;
    
    std::vector<float> vfp32_heatmap(m_si32_num_classes * si32_spatial_size);
    std::vector<float> vfp32_wh(2 * si32_spatial_size);
    std::vector<float> vfp32_offset(2 * si32_spatial_size);
    std::vector<float> vfp32_quality(si32_spatial_size);
    
    cudaMemcpy(vfp32_heatmap.data(), heatmap_it->second, vfp32_heatmap.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(vfp32_wh.data(), wh_it->second, vfp32_wh.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(vfp32_offset.data(), offset_it->second, vfp32_offset.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(vfp32_quality.data(), quality_it->second, vfp32_quality.size() * sizeof(float), cudaMemcpyDeviceToHost);

    struct Peak {
        float score;
        int class_id;
        int x;
        int y;
    };
    
    auto comp = [](const Peak& a, const Peak& b) {
        return a.score > b.score;
    };
    std::priority_queue<Peak, std::vector<Peak>, decltype(comp)> pq_topk(comp);

    for (int c = 0; c < m_si32_num_classes; ++c) {
        const float* fp32_channel = vfp32_heatmap.data() + c * si32_spatial_size;
        // Skip borders to avoid boundary checks entirely (extremely fast 3x3 Max Pool)
        for (int y = 1; y < si32_H - 1; ++y) {
            int row_offset = y * si32_W;
            for (int x = 1; x < si32_W - 1; ++x) {
                int idx = row_offset + x;
                float fp32_val = fp32_channel[idx];
                if (fp32_val < m_fp32_conf_thresh) continue;
                
                // O(1) unrolled 3x3 max pooling without bounds checks
                if (fp32_channel[idx - si32_W - 1] > fp32_val) continue;
                if (fp32_channel[idx - si32_W]     > fp32_val) continue;
                if (fp32_channel[idx - si32_W + 1] > fp32_val) continue;
                if (fp32_channel[idx - 1]          > fp32_val) continue;
                if (fp32_channel[idx + 1]          > fp32_val) continue;
                if (fp32_channel[idx + si32_W - 1] > fp32_val) continue;
                if (fp32_channel[idx + si32_W]     > fp32_val) continue;
                if (fp32_channel[idx + si32_W + 1] > fp32_val) continue;
                
                if (pq_topk.size() < (size_t)m_si32_top_k) {
                    pq_topk.push({fp32_val, c, x, y});
                } else if (fp32_val > pq_topk.top().score) {
                    pq_topk.pop();
                    pq_topk.push({fp32_val, c, x, y});
                }
            }
        }
    }
    
    std::vector<Peak> v_peaks;
    while (!pq_topk.empty()) {
        v_peaks.push_back(pq_topk.top());
        pq_topk.pop();
    }
    
    float fp32_ratio = std::min((float)m_si32_target_width / size_orig.width, (float)m_si32_target_height / size_orig.height);
    float fp32_pad_w = (m_si32_target_width - size_orig.width * fp32_ratio) / 2.0f;
    float fp32_pad_h = (m_si32_target_height - size_orig.height * fp32_ratio) / 2.0f;

    std::vector<cv::Rect> vrect_bboxes;
    std::vector<float> vfp32_confidences;
    std::vector<int> vsi32_class_ids;

    for (const Peak& peak : v_peaks) {
        int idx = peak.y * si32_W + peak.x;
        
        float fp32_score = peak.score;
        float fp32_quality_val = vfp32_quality[idx];
        float fp32_final_score = std::sqrt(fp32_score * fp32_quality_val);
        
        if (fp32_final_score >= m_fp32_conf_thresh) {
            float fp32_offset_x = vfp32_offset[0 * si32_spatial_size + idx];
            float fp32_offset_y = vfp32_offset[1 * si32_spatial_size + idx];
            
            float fp32_cx_grid = peak.x + fp32_offset_x;
            float fp32_cy_grid = peak.y + fp32_offset_y;
            
            float fp32_w_grid = vfp32_wh[0 * si32_spatial_size + idx];
            float fp32_h_grid = vfp32_wh[1 * si32_spatial_size + idx];
            
            float fp32_x1_grid = fp32_cx_grid - fp32_w_grid / 2.0f;
            float fp32_y1_grid = fp32_cy_grid - fp32_h_grid / 2.0f;
            
            float fp32_x1_padded = fp32_x1_grid * si32_down_ratio;
            float fp32_y1_padded = fp32_y1_grid * si32_down_ratio;
            float fp32_w_padded = fp32_w_grid * si32_down_ratio;
            float fp32_h_padded = fp32_h_grid * si32_down_ratio;
            
            float fp32_x1 = (fp32_x1_padded - fp32_pad_w) / fp32_ratio;
            float fp32_y1 = (fp32_y1_padded - fp32_pad_h) / fp32_ratio;
            float fp32_w_orig = fp32_w_padded / fp32_ratio;
            float fp32_h_orig = fp32_h_padded / fp32_ratio;
            
            vrect_bboxes.emplace_back(cv::Rect(std::round(fp32_x1), std::round(fp32_y1), std::round(fp32_w_orig), std::round(fp32_h_orig)));
            vfp32_confidences.push_back(fp32_final_score);
            vsi32_class_ids.push_back(peak.class_id);
        }
    }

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

RFDetrPostprocessor::RFDetrPostprocessor(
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

std::vector<Detection> RFDetrPostprocessor::process(const std::map<std::string, void*>& mapstrpv_device_buffers, const cv::Size& size_orig) {
    std::vector<Detection> vdet_detections;
    auto dets_it = mapstrpv_device_buffers.find("dets");
    auto labs_it = mapstrpv_device_buffers.find("labels");
    if (dets_it == mapstrpv_device_buffers.end() || labs_it == mapstrpv_device_buffers.end() || 
        !dets_it->second || !labs_it->second) {
        std::cerr << "[Postprocessor] Error: Null output pointers" << std::endl;
        return vdet_detections;
    }
    
    void* pv_dets_buffer = dets_it->second;
    void* pv_labs_buffer = labs_it->second;

    std::vector<float> vfp32_host_dets(m_si32_max_boxes * 4);
    std::vector<float> vfp32_host_labels(m_si32_max_boxes * m_si32_num_classes);

    cudaMemcpy(vfp32_host_dets.data(), pv_dets_buffer, m_si32_max_boxes * 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(vfp32_host_labels.data(), pv_labs_buffer, m_si32_max_boxes * m_si32_num_classes * sizeof(float), cudaMemcpyDeviceToHost);

    float fp32_ratio = std::min((float)m_si32_target_width / size_orig.width, (float)m_si32_target_height / size_orig.height);
    float fp32_pad_w = (m_si32_target_width - size_orig.width * fp32_ratio) / 2.0f;
    float fp32_pad_h = (m_si32_target_height - size_orig.height * fp32_ratio) / 2.0f;

    std::vector<cv::Rect> vrect_bboxes;
    std::vector<float> vfp32_confidences;
    std::vector<int> vsi32_class_ids;

    for (int si32_i = 0; si32_i < m_si32_max_boxes; ++si32_i) {
        int si32_label_offset = si32_i * m_si32_num_classes;
        float fp32_max_score = 0.0f;
        int si32_best_class = -1;
        for (int si32_c = 0; si32_c < m_si32_num_classes; ++si32_c) {
            float fp32_raw_score = vfp32_host_labels[si32_label_offset + si32_c];
            // Apply sigmoid activation to unnormalized logit
            float fp32_score = 1.0f / (1.0f + std::exp(-fp32_raw_score));
            if (fp32_score > fp32_max_score) {
                fp32_max_score = fp32_score;
                si32_best_class = si32_c;
            }
        }

        if (fp32_max_score >= m_fp32_conf_thresh) {
            int si32_det_offset = si32_i * 4;
            // Scale DETR's normalized coordinates [0, 1] back to the target width and height
            float fp32_cx = vfp32_host_dets[si32_det_offset] * m_si32_target_width;
            float fp32_cy = vfp32_host_dets[si32_det_offset + 1] * m_si32_target_height;
            float fp32_w = vfp32_host_dets[si32_det_offset + 2] * m_si32_target_width;
            float fp32_h = vfp32_host_dets[si32_det_offset + 3] * m_si32_target_height;

            float fp32_x1_padded = fp32_cx - fp32_w / 2.0f;
            float fp32_y1_padded = fp32_cy - fp32_h / 2.0f;
            float fp32_x1 = (fp32_x1_padded - fp32_pad_w) / fp32_ratio;
            float fp32_y1 = (fp32_y1_padded - fp32_pad_h) / fp32_ratio;
            float fp32_w_orig = fp32_w / fp32_ratio;
            float fp32_h_orig = fp32_h / fp32_ratio;

            vrect_bboxes.emplace_back(cv::Rect(std::round(fp32_x1), std::round(fp32_y1), std::round(fp32_w_orig), std::round(fp32_h_orig)));
            vfp32_confidences.push_back(fp32_max_score);
            vsi32_class_ids.push_back(si32_best_class);
        }
    }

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
