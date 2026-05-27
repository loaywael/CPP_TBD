#include "postprocessor.hpp"
#include "../model/rfdetr.hpp"
#include <iostream>


namespace trt {

RFDetrPostprocessor::RFDetrPostprocessor(
    int num_classes, 
    int max_boxes, 
    int target_width, 
    int target_height, 
    float conf_thresh, 
    float nms_thresh)
    : m_num_classes(num_classes), 
      m_max_boxes(max_boxes), 
      m_target_width(target_width), 
      m_target_height(target_height), 
      m_conf_thresh(conf_thresh), 
      m_nms_thresh(nms_thresh) {}

std::vector<Detection> RFDetrPostprocessor::process(const void* device_buffer, const cv::Size& orig_size) {
    std::vector<Detection> detections;
    if (!device_buffer) return detections;

    const RFDetrOutputs* outputs = static_cast<const RFDetrOutputs*>(device_buffer);
    if (!outputs || !outputs->dets_buffer || !outputs->labels_buffer) {
        std::cerr << "[Postprocessor] Error: Null output pointers" << std::endl;
        return detections;
    }

    std::vector<float> host_dets(m_max_boxes * 4);
    std::vector<float> host_labels(m_max_boxes * m_num_classes);

    cudaMemcpy(host_dets.data(), outputs->dets_buffer, m_max_boxes * 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(host_labels.data(), outputs->labels_buffer, m_max_boxes * m_num_classes * sizeof(float), cudaMemcpyDeviceToHost);

    float r = std::min((float)m_target_width / orig_size.width, (float)m_target_height / orig_size.height);
    float pad_w = (m_target_width - orig_size.width * r) / 2.0f;
    float pad_h = (m_target_height - orig_size.height * r) / 2.0f;

    std::vector<cv::Rect> bboxes;
    std::vector<float> confidences;
    std::vector<int> class_ids;

    for (int i = 0; i < m_max_boxes; ++i) {
        int label_offset = i * m_num_classes;
        float max_score = 0.0f;
        int best_class = -1;
        for (int c = 0; c < m_num_classes; ++c) {
            float raw_score = host_labels[label_offset + c];
            // Apply sigmoid activation to unnormalized logit
            float score = 1.0f / (1.0f + std::exp(-raw_score));
            if (score > max_score) {
                max_score = score;
                best_class = c;
            }
        }

        if (max_score >= m_conf_thresh) {
            int det_offset = i * 4;
            // Scale DETR's normalized coordinates [0, 1] back to the target width and height
            float cx = host_dets[det_offset] * m_target_width;
            float cy = host_dets[det_offset + 1] * m_target_height;
            float w = host_dets[det_offset + 2] * m_target_width;
            float h = host_dets[det_offset + 3] * m_target_height;

            float x1_padded = cx - w / 2.0f;
            float y1_padded = cy - h / 2.0f;
            float x1 = (x1_padded - pad_w) / r;
            float y1 = (y1_padded - pad_h) / r;
            float w_orig = w / r;
            float h_orig = h / r;

            bboxes.emplace_back(cv::Rect(std::round(x1), std::round(y1), std::round(w_orig), std::round(h_orig)));
            confidences.push_back(max_score);
            class_ids.push_back(best_class);
        }
    }

    std::vector<int> nms_indices;
    cv::dnn::NMSBoxes(bboxes, confidences, m_conf_thresh, m_nms_thresh, nms_indices);

    for (int idx : nms_indices) {
        Detection det;
        det.bbox = cv::Rect2f(bboxes[idx].x, bboxes[idx].y, bboxes[idx].width, bboxes[idx].height);
        det.confidence = confidences[idx];
        det.class_id = class_ids[idx];
        
        // Populate standard labels for COCO if available, or class index
        det.label = "Class " + std::to_string(det.class_id);
        detections.push_back(det);
    }
    return detections;
}

} // namespace trt
