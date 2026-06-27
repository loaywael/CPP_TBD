/**
 * @file pipeline.cpp
 * @brief Common helper functions implementation for setting up the TensorRT engine and signal handlers.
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

#include "pipeline.hpp"
#include "plugins/preprocessor.hpp"
#include "plugins/postprocessor.hpp"
#include <iostream>
#include <csignal>
#include <algorithm>

namespace trt {

std::atomic<bool> g_b_running(true);

static void signalHandler(int si32_signum) {
    std::cout << "\n[System] Shutdown signal (" << si32_signum << ") received. Terminating pipeline...\n";
    g_b_running = false;
}

void setupSignalHandlers() {
    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);
}

std::shared_ptr<TrtEngine> setupEngine(const std::string& str_engine_path, float fp32_conf_thresh, float fp32_iou_thresh) {
    auto shptr_engine = std::make_shared<TrtEngine>();

    std::cout << "[System] Loading Model Engine: " << str_engine_path << " ...\n";
    if (!shptr_engine->load(str_engine_path)) {
        std::cerr << "\n[System] ERROR: Failed to load target engine file: '" << str_engine_path << "'\n"
                  << "  Please place a valid TensorRT engine file or build one from ONNX via:\n"
                  << "  $ trtexec --onnx=model.onnx --saveEngine=model.engine --fp16\n\n"
                  << "  (To allow compilation verification, the application will exit gracefully)\n";
        return nullptr;
    }

    int si32_input_w = shptr_engine->getInputWidth();
    int si32_input_h = shptr_engine->getInputHeight();
    int si32_num_classes = shptr_engine->getNumClasses();
    int si32_max_boxes = shptr_engine->getMaxBoxes();

    std::cout << "[System] Engine Configured Dynamically:\n"
              << "  -> Resolution:  " << si32_input_w << "x" << si32_input_h << "\n"
              << "  -> Max Queries: " << si32_max_boxes << "\n"
              << "  -> Classes:     " << si32_num_classes << "\n";

    std::shared_ptr<IPreprocessor> shptr_preprocessor;
    std::shared_ptr<IPostprocessor> shptr_postprocessor;

    std::string str_lower_path = str_engine_path;
    std::transform(str_lower_path.begin(), str_lower_path.end(), str_lower_path.begin(), ::tolower);
    if (str_lower_path.find("centernet") != std::string::npos || str_lower_path.find("pvt") != std::string::npos) {
        std::cout << "[System] Detected CenterNet Architecture based on filename.\n";
        shptr_preprocessor = std::make_shared<CenterNetPreprocessor>(si32_input_w, si32_input_h);
        shptr_postprocessor = std::make_shared<CenterNetPostprocessor>(si32_num_classes, si32_input_w, si32_input_h, fp32_conf_thresh, fp32_iou_thresh);
    } else {
        std::cout << "[System] Detected RF-DETR Architecture based on filename.\n";
        shptr_preprocessor = std::make_shared<RFDetrPreprocessor>(si32_input_w, si32_input_h);
        shptr_postprocessor = std::make_shared<RFDetrPostprocessor>(si32_num_classes, si32_max_boxes, si32_input_w, si32_input_h, fp32_conf_thresh, fp32_iou_thresh);
    }

    shptr_engine->registerPlugins(shptr_preprocessor, shptr_postprocessor);
    return shptr_engine;
}

bool isVideoFile(const std::string& str_path) {
    if (str_path == "synthetic" || str_path.empty()) return false;
    size_t ui_dot_idx = str_path.find_last_of(".");
    if (ui_dot_idx == std::string::npos) return false;
    std::string str_ext = str_path.substr(ui_dot_idx);
    for (auto& char_c : str_ext) char_c = std::tolower(char_c);
    return (str_ext == ".mp4" || str_ext == ".avi" || str_ext == ".mkv" || str_ext == ".mov" || str_ext == ".mpv");
}

} // namespace trt
