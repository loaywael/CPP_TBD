#pragma once
#include "../core/scheme.hpp"
#include <opencv2/opencv.hpp>
#include <vector>


namespace trt {

/**
 * @brief Draws bounding boxes and labels on an image with a premium aesthetic.
 * @param image The image to overlay detections on.
 * @param detections List of object detections.
 */
void drawDetections(cv::Mat& image, const std::vector<Detection>& detections);

/**
 * @brief Draws the current FPS annotation on the top-left corner of the image.
 * @param image The image to overlay FPS on.
 * @param fps The FPS value to display.
 */
void drawFPS(cv::Mat& image, double fps);

} // namespace trt
