/**
 * @file safe_queue.hpp
 * @brief Thread-safe queue template implementing a drop-oldest congestion control policy for streaming.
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
#include <queue>
#include <mutex>
#include <condition_variable>
#include <chrono>

namespace trt {

/**
 * @brief Thread-safe queue with a real-time "drop-oldest" policy for live streams.
 */
template <typename T>
class SafeQueue {
public:
    SafeQueue() = default;
    
    void push(const T& value_input, size_t ui_max_size = 3) {
        std::unique_lock<std::mutex> lock_queue(m_mutex_queue);
        
        // Evict oldest elements if queue gets congested to eliminate stream delay
        while (m_q_elements.size() >= ui_max_size) {
            m_q_elements.pop();
        }
        
        m_q_elements.push(value_input);
        lock_queue.unlock();
        m_cv_queue.notify_one();
    }

    bool pop(T& value_output, int si32_timeout_ms = 100) {
        std::unique_lock<std::mutex> lock_queue(m_mutex_queue);
        if (m_cv_queue.wait_for(lock_queue, std::chrono::milliseconds(si32_timeout_ms), [this] { return !m_q_elements.empty(); })) {
            value_output = m_q_elements.front();
            m_q_elements.pop();
            return true;
        }
        return false;
    }

    size_t size() {
        std::lock_guard<std::mutex> lock_queue(m_mutex_queue);
        return m_q_elements.size();
    }

    bool empty() {
        std::lock_guard<std::mutex> lock_queue(m_mutex_queue);
        return m_q_elements.empty();
    }

private:
    std::queue<T> m_q_elements;
    std::mutex m_mutex_queue;
    std::condition_variable m_cv_queue;
};

} // namespace trt
