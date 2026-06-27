/**
 * @file pipeline.hpp
 * @brief Application-layer pipeline configurator and stream classification utilities.
 * 
 * Defines factory methods and application-specific logic for assembling the TensorRT Inference Pipeline.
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
#include <string>
#include <memory>
#include <atomic>
#include "engine/trt.hpp"

namespace trt {

// Global atomic running flag for graceful shutdown
extern std::atomic<bool> g_b_running;

/**
 * @brief Sets up signal handlers (SIGINT, SIGTERM) to trigger graceful pipeline shutdown.
 */
void setupSignalHandlers();

/**
 * @brief Helper function to initialize, load model, and configure pre/post processors.
 * 
 * @param str_engine_path Path to the serialized TensorRT engine file.
 * @param fp32_conf_thresh Confidence score threshold for postprocessor.
 * @param fp32_iou_thresh NMS IoU threshold for postprocessor.
 * @return std::shared_ptr<TrtEngine> Configured engine pointer, or nullptr on failure.
 */
std::shared_ptr<TrtEngine> setupEngine(const std::string& str_engine_path, float fp32_conf_thresh, float fp32_iou_thresh);

/**
 * @brief Checks if a path points to a local video file based on file extension.
 * 
 * @param str_path The file path or RTSP URL.
 * @return true if path represents a local video file, false otherwise.
 */
bool isVideoFile(const std::string& str_path);

} // namespace trt
