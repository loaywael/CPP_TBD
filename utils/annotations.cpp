/**
 * @file annotations.cpp
 * @brief Premium aesthetics drawing tools implementation utilizing custom colors and drop-shadow overlays.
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

#include "annotations.hpp"
#include <iomanip>
#include <sstream>

namespace trt {

// A collection of sleek, modern BGR colors for premium aesthetics
const std::vector<cv::Scalar> vcv_CURATED_COLORS = {
    cv::Scalar(67, 112, 255),   // Vibrant Coral/Orange
    cv::Scalar(212, 188, 0),    // Rich Cyan
    cv::Scalar(176, 39, 156),   // Sleek Royal Violet
    cv::Scalar(50, 125, 46),    // Emerald Green
    cv::Scalar(255, 121, 41),   // Electric Blue
    cv::Scalar(7, 193, 255),    // Golden Amber
    cv::Scalar(53, 57, 229)     // Crimson Red
};

void drawDetections(cv::Mat& mat_image, const std::vector<Detection>& vdet_detections) {
    for (const auto& det_obj : vdet_detections) {
        // Enforce valid coordinate range within image frame
        cv::Rect2f rect2f_validated = det_obj.rect2f_bbox;
        rect2f_validated.x = std::max(0.0f, rect2f_validated.x);
        rect2f_validated.y = std::max(0.0f, rect2f_validated.y);
        rect2f_validated.width = std::min(static_cast<float>(mat_image.cols) - rect2f_validated.x, rect2f_validated.width);
        rect2f_validated.height = std::min(static_cast<float>(mat_image.rows) - rect2f_validated.y, rect2f_validated.height);

        if (rect2f_validated.width <= 0 || rect2f_validated.height <= 0) continue;

        cv::Scalar color_scalar = vcv_CURATED_COLORS[det_obj.si32_class_id % vcv_CURATED_COLORS.size()];
        
        // 1. Draw premium sleek bounding box
        cv::rectangle(mat_image, rect2f_validated, color_scalar, 2, cv::LINE_AA);
        
        // 2. Draw modern text banner for labels and confidence
        std::stringstream ss_label;
        ss_label << det_obj.str_label << " " << std::fixed << std::setprecision(2) << det_obj.fp32_confidence;
        std::string str_text = ss_label.str();
        
        int si32_base_line = 0;
        cv::Size size_text = cv::getTextSize(str_text, cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, &si32_base_line);
        
        // Calculate background rectangle for the text banner
        cv::Point pt_banner_p1 = cv::Point(rect2f_validated.x, rect2f_validated.y - size_text.height - 6);
        cv::Point pt_banner_p2 = cv::Point(rect2f_validated.x + size_text.width + 10, rect2f_validated.y);
        
        // Handle out-of-boundary checks for the banner at the top of the frame
        if (pt_banner_p1.y < 0) {
            pt_banner_p1.y = rect2f_validated.y;
            pt_banner_p2.y = rect2f_validated.y + size_text.height + 6;
            
            // Draw filled banner
            cv::rectangle(mat_image, pt_banner_p1, pt_banner_p2, color_scalar, cv::FILLED);
            
            // Write text inside the banner
            cv::putText(mat_image, str_text, cv::Point(rect2f_validated.x + 5, rect2f_validated.y + size_text.height + 2),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        } else {
            // Draw filled banner
            cv::rectangle(mat_image, pt_banner_p1, pt_banner_p2, color_scalar, cv::FILLED);
            
            // Write text inside the banner
            cv::putText(mat_image, str_text, cv::Point(rect2f_validated.x + 5, rect2f_validated.y - 4),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        }
    }
}

void drawFPS(cv::Mat& mat_image, double fp64_fps) {
    std::stringstream ss_fps;
    ss_fps << "FPS: " << std::fixed << std::setprecision(1) << fp64_fps;
    std::string str_fps_text = ss_fps.str();
    
    // Draw modern drop-shadow overlay
    cv::putText(mat_image, str_fps_text, cv::Point(12, 32), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(mat_image, str_fps_text, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(46, 204, 113), 2, cv::LINE_AA);
}

} // namespace trt
