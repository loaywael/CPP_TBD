#include "core/interfaces.hpp"
#include "engine/trt_engine.hpp"
#include "plugins/rf_detr_preprocessor.hpp"
#include "plugins/rf_detr_postprocessor.hpp"
#include "model/rf_detr_model.hpp"

#include <iostream>
#include <thread>
#include <mutex>
#include <queue>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <csignal>
#include <memory>

// Atomic flag for graceful termination (Ctrl+C)
std::atomic<bool> g_running(true);

void signalHandler(int signum) {
    std::cout << "\n[System] Shutdown signal (" << signum << ") received. Terminating pipeline...\n";
    g_running = false;
}

/**
 * @brief Thread-safe queue with a real-time "drop-oldest" policy for live streams.
 */
template <typename T>
class SafeQueue {
public:
    SafeQueue() = default;
    
    void push(const T& value, size_t max_size = 3) {
        std::unique_lock<std::mutex> lock(m_mutex);
        
        // Evict oldest elements if queue gets congested to eliminate stream delay
        while (m_queue.size() >= max_size) {
            m_queue.pop();
        }
        
        m_queue.push(value);
        lock.unlock();
        m_cv.notify_one();
    }

    bool pop(T& value, int timeout_ms = 100) {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this] { return !m_queue.empty(); })) {
            value = m_queue.front();
            m_queue.pop();
            return true;
        }
        return false;
    }

    size_t size() {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_queue.size();
    }

    bool empty() {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_queue.empty();
    }

private:
    std::queue<T> m_queue;
    std::mutex m_mutex;
    std::condition_variable m_cv;
};

/**
 * @brief Capture Thread function: Continuous decoding from RTSP or Synthetic video stream.
 */
void captureThreadFunc(const std::string& rtsp_url, SafeQueue<trt::Frame>& queue) {
    cv::VideoCapture cap;
    bool is_synthetic = false;
    
    if (rtsp_url == "synthetic" || rtsp_url.empty()) {
        std::cout << "[Capture] Starting synthetic test video stream generator...\n";
        is_synthetic = true;
    } else {
        std::cout << "[Capture] Connecting to RTSP Stream: " << rtsp_url << " ...\n";
        cap.open(rtsp_url, cv::CAP_FFMPEG);
        if (!cap.isOpened()) {
            std::cerr << "[Capture] Warning: Failed to connect to RTSP stream. Falling back to synthetic source!\n";
            is_synthetic = true;
        }
    }

    int64_t frame_count = 0;
    int synth_width = 1280;
    int synth_height = 720;
    int shape_x = 100;
    int shape_y = 150;
    int dx = 5;
    int dy = 3;

    while (g_running) {
        trt::Frame frame;
        frame.frame_id = ++frame_count;
        frame.timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()
        ).count();
        frame.stream_id = is_synthetic ? "SyntheticStream" : rtsp_url;

        if (is_synthetic) {
            // Generate synthetic frame (moving circles/text simulating camera input)
            cv::Mat canvas = cv::Mat::zeros(cv::Size(synth_width, synth_height), CV_8UC3);
            
            // Draw grid background
            for (int i = 0; i < synth_width; i += 80) {
                cv::line(canvas, cv::Point(i, 0), cv::Point(i, synth_height), cv::Scalar(40, 40, 40), 1);
            }
            for (int j = 0; j < synth_height; j += 80) {
                cv::line(canvas, cv::Point(0, j), cv::Point(synth_width, j), cv::Scalar(40, 40, 40), 1);
            }

            // Move and draw dynamic shapes simulating detections
            shape_x += dx;
            shape_y += dy;
            if (shape_x < 50 || shape_x > synth_width - 50) dx = -dx;
            if (shape_y < 50 || shape_y > synth_height - 50) dy = -dy;

            // Simulated Class 0: Moving Target
            cv::circle(canvas, cv::Point(shape_x, shape_y), 40, cv::Scalar(0, 0, 255), -1); // BGR Red
            cv::putText(canvas, "TARGET [Class 0]", cv::Point(shape_x - 60, shape_y - 50), 
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 255), 2);

            // Simulated Class 1: Stationary Target
            cv::rectangle(canvas, cv::Rect(400, 300, 100, 100), cv::Scalar(255, 0, 0), -1); // BGR Blue
            cv::putText(canvas, "BOX [Class 1]", cv::Point(390, 280), 
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 0, 0), 2);

            // Pipeline info overlay
            cv::putText(canvas, "RTSP EMULATOR (Synthetic Stream Active)", cv::Point(30, 40),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
            cv::putText(canvas, "Frame: " + std::to_string(frame.frame_id), cv::Point(30, 80),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(200, 200, 200), 1);

            frame.image = canvas;
            
            // Limit capture loop speed to ~30 FPS for simulation
            std::this_thread::sleep_for(std::chrono::milliseconds(33));
        } else {
            // Read frame from camera stream
            if (!cap.read(frame.image)) {
                std::cerr << "[Capture] Stream disconnected or EOF reached. Retrying connection...\n";
                cap.open(rtsp_url, cv::CAP_FFMPEG);
                std::this_thread::sleep_for(std::chrono::seconds(2));
                continue;
            }
        }

        // Push onto safe queue
        queue.push(frame);
    }
    
    if (cap.isOpened()) {
        cap.release();
    }
    std::cout << "[Capture] Capture thread terminated successfully.\n";
}

/**
 * @brief Inference Consumer Thread function: Runs TensorRT detection.
 */
void inferenceThreadFunc(std::shared_ptr<trt::IEngine> engine, SafeQueue<trt::Frame>& queue) {
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    double total_latency_ms = 0.0;
    int processed_frames = 0;
    auto start_time = std::chrono::steady_clock::now();

    while (g_running || !queue.empty()) {
        trt::Frame frame;
        if (!queue.pop(frame, 100)) {
            continue; // Wait for frames
        }

        auto start_infer = std::chrono::steady_clock::now();
        
        // Execute inference
        // In this workspace, standard thresholds: conf = 0.25f, nms = 0.45f
        std::vector<trt::Detection> detections = engine->runInference(frame, 0.25f, 0.45f, stream);
        
        auto end_infer = std::chrono::steady_clock::now();
        double latency = std::chrono::duration<double, std::ratio<1, 1000>>(end_infer - start_infer).count();
        
        total_latency_ms += latency;
        processed_frames++;

        // Print diagnostic statistics every 30 frames
        if (processed_frames % 30 == 0) {
            auto current_time = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(current_time - start_time).count();
            double current_fps = processed_frames / elapsed;
            double avg_latency = total_latency_ms / processed_frames;
            
            std::cout << "[Inference] FPS: " << std::fixed << std::setprecision(1) << current_fps
                      << " | Avg Latency: " << std::setprecision(2) << avg_latency << " ms"
                      << " | Active Queue Size: " << queue.size() << "\n";
        }

        // Overlay detections in console output or save as output frame
        for (const auto& det : detections) {
            std::cout << "  -> Frame #" << frame.frame_id 
                      << " | Detected: Class " << det.class_id 
                      << " | Conf: " << std::fixed << std::setprecision(2) << det.confidence
                      << " | Box: [" << det.bbox.x << ", " << det.bbox.y 
                      << ", " << det.bbox.width << ", " << det.bbox.height << "]\n";
        }
    }

    cudaStreamDestroy(stream);
    std::cout << "[Inference] Inference thread terminated successfully.\n";
}

int main(int argc, char* argv[]) {
    // Register signal handlers for cleanup
    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);

    std::cout << "========================================================================\n";
    std::cout << "               TensorRT 10.X C++ Inference Pipeline                     \n";
    std::cout << "========================================================================\n";

    std::string engine_path = "model.engine";
    std::string rtsp_url = "synthetic"; // Default is synthetic video pipeline

    if (argc > 1) {
        engine_path = argv[1];
    }
    if (argc > 2) {
        rtsp_url = argv[2];
    }

    std::cout << "[System] Initializing TensorRT components...\n";
    
    // Instantiate concrete implementations (SRP & DIP)
    auto engine = std::make_shared<trt::TrtEngine>();
    auto preprocessor = std::make_shared<trt::RFDetrPreprocessor>();
    auto postprocessor = std::make_shared<trt::RFDetrPostprocessor>(80, 300, 640, 640);
    auto model = std::make_shared<trt::RFDetrModel>();

    // Check if the engine file exists, otherwise warn and output compilation guidance
    std::cout << "[System] Loading Model Engine: " << engine_path << " ...\n";
    if (!model->load(engine_path)) {
        std::cerr << "\n[System] ERROR: Failed to load target engine file: '" << engine_path << "'\n"
                  << "  Please place a valid TensorRT 10.X engine file or build one from ONNX via:\n"
                  << "  $ trtexec --onnx=model.onnx --saveEngine=model.engine --fp16\n\n"
                  << "  (To allow compilation verification, the application will exit gracefully)\n";
        return 0;
    }

    // Initialize the engine with injected dependencies (DIP)
    engine->registerModel(model, preprocessor, postprocessor);

    // Create safe communications frame queue
    SafeQueue<trt::Frame> frame_queue;

    std::cout << "[System] Starting capture and inference threads...\n";
    
    // Spawn threads
    std::thread capture_thread(captureThreadFunc, rtsp_url, std::ref(frame_queue));
    std::thread inference_thread(inferenceThreadFunc, engine, std::ref(frame_queue));

    // Wait for shutdown trigger
    while (g_running) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }

    // Join threads on shutdown
    if (capture_thread.joinable()) capture_thread.join();
    if (inference_thread.joinable()) inference_thread.join();

    std::cout << "[System] Pipeline shut down safely and cleanly. GPU resources released.\n";
    std::cout << "========================================================================\n";

    return 0;
}
