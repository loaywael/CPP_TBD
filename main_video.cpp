/**
 * @file main_video.cpp
 * @brief Entry point for the sequential local video processing pipeline (annotating and saving mp4 files).
 * 
 * Application layer for the TensorRT Inference Pipeline.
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
#include "core/interfaces.hpp"
#include "engine/trt.hpp"
#include "utils/pipeline.hpp"
#include "utils/annotations.hpp"
#include <iostream>
#include <chrono>
#include <memory>
#include <iomanip>
#include <algorithm>
#include <fstream>
#include <map>
int main(int argc, char* argv[]) {
    // Register signal handlers for cleanup
    trt::setupSignalHandlers();

    std::cout << "========================================================================\n";
    std::cout << "        TensorRT 8.x C++ Local Video Processing (Sequential)            \n";
    std::cout << "========================================================================\n";

    std::string str_engine_path = "model.engine";
    std::string str_video_path = "test.mp4"; // Default fallback video file path

    if (argc > 1) {
        str_engine_path = argv[1];
    }
    if (argc > 2) {
        str_video_path = argv[2];
    }

    float fp32_conf_thresh = 0.3f;
    float fp32_iou_thresh = 0.5f;

    auto shptr_engine = trt::setupEngine(str_engine_path, fp32_conf_thresh, fp32_iou_thresh);
    if (!shptr_engine) {
        return 0; // Exit gracefully if setup failed (to verify compilation)
    }

    cv::VideoCapture video_cap;
    bool b_is_device_index = !str_video_path.empty() && std::all_of(str_video_path.begin(), str_video_path.end(), ::isdigit);
    if (b_is_device_index) {
        int si32_device_id = std::stoi(str_video_path);
        std::cout << "[System] Opening Local Camera: Device " << si32_device_id << " ...\n";
        video_cap.open(si32_device_id, cv::CAP_ANY);
    } else {
        std::cout << "[System] Opening Video File: " << str_video_path << " ...\n";
        video_cap.open(str_video_path, cv::CAP_FFMPEG);
    }

    if (!video_cap.isOpened()) {
        std::cerr << "[System] ERROR: Failed to open input source: " << str_video_path << "\n";
        return 1;
    }

    double fp64_video_fps = video_cap.get(cv::CAP_PROP_FPS);
    if (fp64_video_fps <= 0.0) fp64_video_fps = 30.0;
    int si32_width = static_cast<int>(video_cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int si32_height = static_cast<int>(video_cap.get(cv::CAP_PROP_FRAME_HEIGHT));

    // Ensure output directory exists
    int ret = system("mkdir -p output");
    (void)ret;
    
    // Construct output file path
    std::string str_out_filename;
    if (b_is_device_index) {
        str_out_filename = "camera_" + str_video_path + "_annotated.mp4";
    } else {
        size_t last_slash = str_video_path.find_last_of("/\\");
        std::string filename = (last_slash == std::string::npos) ? str_video_path : str_video_path.substr(last_slash + 1);
        size_t last_dot = filename.find_last_of('.');
        std::string stem = (last_dot == std::string::npos) ? filename : filename.substr(0, last_dot);
        str_out_filename = stem + "_annotated.mp4";
    }
    std::string str_output_path = "output/" + str_out_filename;

    std::cout << "[System] Saving annotated video to: " << str_output_path << " (" << si32_width << "x" << si32_height << " @ " << fp64_video_fps << " FPS)\n";

    // Load class labels for console printing
    std::vector<std::string> labels;
    std::ifstream file_labels("deepstream/labels.txt");
    if (file_labels.is_open()) {
        std::string line;
        while (std::getline(file_labels, line)) {
            if (!line.empty()) labels.push_back(line);
        }
    }

    cv::VideoWriter video_writer(
        str_output_path,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fp64_video_fps,
        cv::Size(si32_width, si32_height)
    );

    if (!video_writer.isOpened()) {
        std::cerr << "[System] ERROR: Failed to create video writer at: " << str_output_path << "\n";
        return 1;
    }

    cudaStream_t cuda_stream;
    cudaStreamCreate(&cuda_stream);

    int si32_frame_count = 0;
    double fp64_total_latency_ms = 0.0;
    auto time_start = std::chrono::steady_clock::now();

    while (trt::g_b_running) {
        trt::Frame frame_obj;
        frame_obj.si64_frame_id = ++si32_frame_count;
        frame_obj.si64_timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()
        ).count();
        frame_obj.str_stream_id = str_video_path;

        if (!video_cap.read(frame_obj.mat_image)) {
            std::cout << "[System] Reached End of File (EOF) or stream finished.\n";
            break;
        }

        auto time_start_infer = std::chrono::steady_clock::now();
        std::vector<trt::Detection> vdet_detections = shptr_engine->runInference(frame_obj, cuda_stream);
        auto time_end_infer = std::chrono::steady_clock::now();
        
        double fp64_latency_ms = std::chrono::duration<double, std::ratio<1, 1000>>(time_end_infer - time_start_infer).count();
        fp64_total_latency_ms += fp64_latency_ms;

        // Print detections summary to console
        std::map<int, int> class_counts;
        for (const auto& det_obj : vdet_detections) {
            class_counts[det_obj.si32_class_id]++;
        }
        
        std::cout << "\n========================================\n";
        std::cout << "[Sequential] Frame #" << frame_obj.si64_frame_id << " Summary:\n";
        if (class_counts.empty()) {
            std::cout << "  No detections.\n";
        } else {
            std::cout << "  ";
            for (auto const& pair : class_counts) {
                int cls_id = pair.first;
                int count = pair.second;
                std::string cls_name = (cls_id >= 0 && cls_id < (int)labels.size()) ? labels[cls_id] : "Class " + std::to_string(cls_id);
                std::cout << cls_name << ": " << count << " | ";
            }
            std::cout << "\n";
        }
        std::cout << "========================================\n";

        // Draw bounding boxes on the frame
        trt::drawDetections(frame_obj.mat_image, vdet_detections);

        // Calculate and overlay current FPS (instantaneous)
        double fp64_current_fps = 1000.0 / (fp64_latency_ms > 0.0 ? fp64_latency_ms : 1.0);
        trt::drawFPS(frame_obj.mat_image, fp64_current_fps);

        video_writer.write(frame_obj.mat_image);

        if (si32_frame_count % 30 == 0) {
            double fp64_avg_latency_ms = fp64_total_latency_ms / si32_frame_count;
            std::cout << "[Inference] Processed frame #" << si32_frame_count 
                      << " | Current Frame FPS: " << std::fixed << std::setprecision(1) << fp64_current_fps
                      << " | Avg Latency: " << std::setprecision(2) << fp64_avg_latency_ms << " ms\n";
        }
    }

    auto time_end = std::chrono::steady_clock::now();
    double fp64_total_elapsed = std::chrono::duration<double>(time_end - time_start).count();
    double fp64_overall_fps = si32_frame_count / (fp64_total_elapsed > 0.0 ? fp64_total_elapsed : 1.0);

    video_cap.release();
    video_writer.release();
    cudaStreamDestroy(cuda_stream);
    
    std::cout << "[System] Video processing completed successfully.\n";
    std::cout << "[System] Overall Stats: Total Frames: " << si32_frame_count 
              << " | Total Time: " << std::fixed << std::setprecision(2) << fp64_total_elapsed << "s"
              << " | Overall Processing Speed: " << std::setprecision(1) << fp64_overall_fps << " FPS\n";
    std::cout << "========================================================================\n";

    return 0;
}
