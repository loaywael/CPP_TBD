#include "rf_detr_postprocessor.hpp"
#include <iostream>

namespace trt {

RFDetrPostprocessor::RFDetrPostprocessor(int num_classes, int max_boxes, int target_width, int target_height)
    : m_num_classes(num_classes), m_max_boxes(max_boxes), m_target_width(target_width), m_target_height(target_height) {}

std::vector<Detection> RFDetrPostprocessor::process(const void* device_buffer, const cv::Size& orig_size, float conf_thresh, float nms_thresh) {
    std::vector<Detection> detections;
    if (!device_buffer) return detections;

    size_t elements = m_max_boxes * (4 + m_num_classes);
    std::vector<float> host_buffer(elements);

    cudaMemcpy(host_buffer.data(), device_buffer, elements * sizeof(float), cudaMemcpyDeviceToHost);

    float r = std::min((float)m_target_width / orig_size.width, (float)m_target_height / orig_size.height);
    float pad_w = (m_target_width - orig_size.width * r) / 2.0f;
    float pad_h = (m_target_height - orig_size.height * r) / 2.0f;

    std::vector<cv::Rect> bboxes;
    std::vector<float> confidences;
    std::vector<int> class_ids;

    for (int i = 0; i < m_max_boxes; ++i) {
        int offset = i * (4 + m_num_classes);
        float cx = host_buffer[offset];
        float cy = host_buffer[offset + 1];
        float w = host_buffer[offset + 2];
        float h = host_buffer[offset + 3];

        float max_score = 0.0f;
        int best_class = -1;
        for (int c = 0; c < m_num_classes; ++c) {
            float score = host_buffer[offset + 4 + c];
            if (score > max_score) {
                max_score = score;
                best_class = c;
            }
        }

        if (max_score >= conf_thresh) {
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
    cv::dnn::NMSBoxes(bboxes, confidences, conf_thresh, nms_thresh, nms_indices);

    for (int idx : nms_indices) {
        Detection det;
        det.bbox = cv::Rect2f(bboxes[idx].x, bboxes[idx].y, bboxes[idx].width, bboxes[idx].height);
        det.confidence = confidences[idx];
        det.class_id = class_ids[idx];
        detections.push_back(det);
    }
    return detections;
}

} // namespace trt
