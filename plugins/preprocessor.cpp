/**
 * @file preprocessor.cpp
 * @brief RF-DETR Preprocessor component implementation using OpenCV dnn for letterbox blob generation.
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

#include "preprocessor.hpp"
#include <iostream>

namespace trt {

RFDetrPreprocessor::RFDetrPreprocessor(int si32_target_width, int si32_target_height) 
    : m_si32_target_width(si32_target_width), m_si32_target_height(si32_target_height) {}

bool RFDetrPreprocessor::process(const Frame& frame_input, void* pv_device_buffer, cudaStream_t stream) {
    if (frame_input.mat_image.empty() || !pv_device_buffer) return false;

    float fp32_ratio = std::min((float)m_si32_target_width / frame_input.mat_image.cols, (float)m_si32_target_height / frame_input.mat_image.rows);
    int si32_new_unpad_w = std::round(frame_input.mat_image.cols * fp32_ratio);
    int si32_new_unpad_h = std::round(frame_input.mat_image.rows * fp32_ratio);

    cv::Mat mat_resized;
    cv::resize(frame_input.mat_image, mat_resized, cv::Size(si32_new_unpad_w, si32_new_unpad_h), 0, 0, cv::INTER_LINEAR);

    int si32_dw = m_si32_target_width - si32_new_unpad_w;
    int si32_dh = m_si32_target_height - si32_new_unpad_h;
    
    cv::Mat mat_padded;
    cv::copyMakeBorder(mat_resized, mat_padded, si32_dh/2, si32_dh - si32_dh/2, si32_dw/2, si32_dw - si32_dw/2, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    cv::Mat mat_blob = cv::dnn::blobFromImage(mat_padded, 1.0f / 255.0f, cv::Size(m_si32_target_width, m_si32_target_height), cv::Scalar(), true, false, CV_32F);

    size_t ui_size_bytes = m_si32_target_width * m_si32_target_height * 3 * sizeof(float);
    cudaError_t cuda_err = cudaMemcpyAsync(pv_device_buffer, mat_blob.ptr<float>(), ui_size_bytes, cudaMemcpyHostToDevice, stream);

    if (stream) cudaStreamSynchronize(stream);
    else cudaDeviceSynchronize();

    return cuda_err == cudaSuccess;
}

} // namespace trt
