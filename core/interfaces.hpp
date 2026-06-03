/**
 * @file interfaces.hpp
 * @brief Abstract interface declarations for engine, preprocessor, and postprocessor modules.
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

#include "scheme.hpp"
#include <memory>
#include <vector>
#include <map>
#include <string>
#include <cuda_runtime_api.h>


namespace trt {

class IPreprocessor {
public:
    virtual ~IPreprocessor() = default;
    virtual bool process(const Frame& frame_input, void* pv_device_buffer, cudaStream_t stream = nullptr) = 0;
};

class IPostprocessor {
public:
    virtual ~IPostprocessor() = default;
    virtual std::vector<Detection> process(
        const std::map<std::string, void*>& mapstrpv_device_buffers, 
        const cv::Size& size_orig
    ) = 0;
};


class IEngine {
public:
    virtual ~IEngine() = default;
    virtual bool load(const std::string& str_engine_path) = 0;
    virtual void registerPlugins(
        std::shared_ptr<IPreprocessor> shptr_preprocessor, 
        std::shared_ptr<IPostprocessor> shptr_postprocessor
    ) = 0;
    virtual std::vector<Detection> runInference(const Frame& frame_input, cudaStream_t stream = nullptr) = 0;
};

} // namespace trt
