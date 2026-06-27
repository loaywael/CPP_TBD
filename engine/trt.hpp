/**
 * @file trt.hpp
 * @brief Generic TensorRT engine execution wrapper.
 * 
 * Part of the TensorRT Inference Pipeline.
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
#include <NvInfer.h>
#include <string>
#include <memory>
#include <vector>
#include <map>

namespace trt {

class TrtEngine : public IEngine {
public:
    TrtEngine();
    ~TrtEngine() override;

    bool load(const std::string& str_engine_path) override;
    
    void registerPlugins(
        std::shared_ptr<IPreprocessor> shptr_preprocessor, 
        std::shared_ptr<IPostprocessor> shptr_postprocessor
    ) override;
                       
    std::vector<Detection> runInference(const Frame& frame_input, cudaStream_t stream = nullptr) override;

    // Getters for dynamic properties queried from the engine
    int getInputWidth() const { return m_si32_input_width; }
    int getInputHeight() const { return m_si32_input_height; }
    int getMaxBoxes() const { return m_si32_max_boxes; }
    int getNumClasses() const { return m_si32_num_classes; }
    void* getInputBuffer() const { return m_pv_input_buffer; }
    const std::map<std::string, void*>& getOutputBuffers() const { return m_mapstrpv_output_buffers; }

private:
    void clear();
    bool allocateBuffers();
    bool infer(cudaStream_t stream = nullptr);

    class TrtLogger : public nvinfer1::ILogger {
    public:
        void log(Severity severity, const char* msg) noexcept override;
    } m_logger;

    std::unique_ptr<nvinfer1::IRuntime> m_uptr_runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> m_uptr_engine;
    std::unique_ptr<nvinfer1::IExecutionContext> m_uptr_context;

    std::shared_ptr<IPreprocessor> m_shptr_preprocessor;
    std::shared_ptr<IPostprocessor> m_shptr_postprocessor;

    void* m_pv_input_buffer = nullptr;
    std::map<std::string, void*> m_mapstrpv_output_buffers;
    std::vector<void*> m_vpv_bindings;
    
    std::string m_str_input_name;
    int m_si32_input_width = 512;
    int m_si32_input_height = 512;
    int m_si32_max_boxes = 300;
    int m_si32_num_classes = 91;
};

} // namespace trt
