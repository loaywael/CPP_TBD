/**
 * @file annotations.hpp
 * @brief Premium aesthetics drawing tools for overlaying object bounding boxes and processing FPS.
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
#include "../core/scheme.hpp"
#include <opencv2/opencv.hpp>
#include <vector>


namespace trt {

/**
 * @brief Draws bounding boxes and labels on an image with a premium aesthetic.
 * @param image The image to overlay detections on.
 * @param detections List of object detections.
 */
void drawDetections(cv::Mat& mat_image, const std::vector<Detection>& vdet_detections);

/**
 * @brief Draws the current FPS annotation on the top-left corner of the image.
 * @param mat_image The image to overlay FPS on.
 * @param fp64_fps The FPS value to display.
 */
void drawFPS(cv::Mat& mat_image, double fp64_fps);

} // namespace trt
