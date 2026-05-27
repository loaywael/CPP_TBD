#include "annotations.hpp"
#include <iomanip>
#include <sstream>


namespace trt {

// A collection of sleek, modern BGR colors for premium aesthetics
const std::vector<cv::Scalar> CURATED_COLORS = {
    cv::Scalar(67, 112, 255),   // Vibrant Coral/Orange
    cv::Scalar(212, 188, 0),    // Rich Cyan
    cv::Scalar(176, 39, 156),   // Sleek Royal Violet
    cv::Scalar(50, 125, 46),    // Emerald Green
    cv::Scalar(255, 121, 41),   // Electric Blue
    cv::Scalar(7, 193, 255),    // Golden Amber
    cv::Scalar(53, 57, 229)     // Crimson Red
};

void drawDetections(cv::Mat& image, const std::vector<Detection>& detections) {
    for (const auto& det : detections) {
        // Enforce valid coordinate range within image frame
        cv::Rect2f validated_rect = det.bbox;
        validated_rect.x = std::max(0.0f, validated_rect.x);
        validated_rect.y = std::max(0.0f, validated_rect.y);
        validated_rect.width = std::min(static_cast<float>(image.cols) - validated_rect.x, validated_rect.width);
        validated_rect.height = std::min(static_cast<float>(image.rows) - validated_rect.y, validated_rect.height);

        if (validated_rect.width <= 0 || validated_rect.height <= 0) continue;

        cv::Scalar color = CURATED_COLORS[det.class_id % CURATED_COLORS.size()];
        
        // 1. Draw premium sleek bounding box
        cv::rectangle(image, validated_rect, color, 2, cv::LINE_AA);
        
        // 2. Draw modern text banner for labels and confidence
        std::stringstream ss;
        ss << det.label << " " << std::fixed << std::setprecision(2) << det.confidence;
        std::string text = ss.str();
        
        int base_line = 0;
        cv::Size text_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, &base_line);
        
        // Calculate background rectangle for the text banner
        cv::Point banner_p1 = cv::Point(validated_rect.x, validated_rect.y - text_size.height - 6);
        cv::Point banner_p2 = cv::Point(validated_rect.x + text_size.width + 10, validated_rect.y);
        
        // Handle out-of-boundary checks for the banner at the top of the frame
        if (banner_p1.y < 0) {
            banner_p1.y = validated_rect.y;
            banner_p2.y = validated_rect.y + text_size.height + 6;
            
            // Draw filled banner
            cv::rectangle(image, banner_p1, banner_p2, color, cv::FILLED);
            
            // Write text inside the banner
            cv::putText(image, text, cv::Point(validated_rect.x + 5, validated_rect.y + text_size.height + 2),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        } else {
            // Draw filled banner
            cv::rectangle(image, banner_p1, banner_p2, color, cv::FILLED);
            
            // Write text inside the banner
            cv::putText(image, text, cv::Point(validated_rect.x + 5, validated_rect.y - 4),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        }
    }
}

void drawFPS(cv::Mat& image, double fps) {
    std::stringstream ss;
    ss << "FPS: " << std::fixed << std::setprecision(1) << fps;
    std::string text = ss.str();
    
    // Draw modern drop-shadow overlay
    cv::putText(image, text, cv::Point(12, 32), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(image, text, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(46, 204, 113), 2, cv::LINE_AA);
}

} // namespace trt
