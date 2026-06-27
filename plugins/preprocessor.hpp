/**
 * @file preprocessor.hpp
 * @brief CenterNet Preprocessor component executing frame resizing, padding, and GPU memory upload.
 * 
 * Part of the TensorRT Inference Pipeline for CenterNet.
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
#include "../core/interfaces.hpp"


namespace trt {

class CenterNetPreprocessor : public IPreprocessor {
public:
    CenterNetPreprocessor(int si32_target_width = 640, int si32_target_height = 640);
    ~CenterNetPreprocessor() override = default;

    bool process(const Frame& frame_input, void* pv_device_buffer, cudaStream_t stream = nullptr) override;

private:
    int m_si32_target_width;
    int m_si32_target_height;
};

class RFDetrPreprocessor : public IPreprocessor {
public:
    RFDetrPreprocessor(int si32_target_width = 640, int si32_target_height = 640);
    ~RFDetrPreprocessor() override = default;

    bool process(const Frame& frame_input, void* pv_device_buffer, cudaStream_t stream = nullptr) override;

private:
    int m_si32_target_width;
    int m_si32_target_height;
};

} // namespace trt
