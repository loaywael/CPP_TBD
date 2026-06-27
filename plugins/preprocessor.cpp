/**
 * @file preprocessor.cpp
 * @brief YOLO11 Preprocessor component implementation using OpenCV dnn for letterbox blob generation for Jetson Nano B01.
 * 
 * Preprocessor of the TensorRT Inference Pipeline for YOLO11.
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
#include <vector>

namespace trt {


YoloPreprocessor::YoloPreprocessor(int si32_target_width, int si32_target_height) 
    : m_si32_target_width(si32_target_width), m_si32_target_height(si32_target_height) {}

bool YoloPreprocessor::process(const Frame& frame_input, void* pv_device_buffer, cudaStream_t stream) {
    if (frame_input.mat_image.empty() || !pv_device_buffer) return false;

    cv::Mat mat_padded = resizeAndPad(frame_input.mat_image);
    cv::Mat mat_float = normalizeAndConvert(mat_padded);
    
    cv::Mat mat_chw;
    hwcToChw(mat_float, mat_chw);

    return uploadToDevice(mat_chw, pv_device_buffer, stream);
}

cv::Mat YoloPreprocessor::resizeAndPad(const cv::Mat& mat_input) const {
    float fp32_ratio = std::min((float)m_si32_target_width / mat_input.cols, (float)m_si32_target_height / mat_input.rows);
    int si32_new_unpad_w = std::round(mat_input.cols * fp32_ratio);
    int si32_new_unpad_h = std::round(mat_input.rows * fp32_ratio);

    cv::Mat mat_resized;
    cv::resize(mat_input, mat_resized, cv::Size(si32_new_unpad_w, si32_new_unpad_h), 0, 0, cv::INTER_LINEAR);

    int si32_dw = m_si32_target_width - si32_new_unpad_w;
    int si32_dh = m_si32_target_height - si32_new_unpad_h;
    
    cv::Mat mat_padded;
    cv::copyMakeBorder(mat_resized, mat_padded, si32_dh/2, si32_dh - si32_dh/2, si32_dw/2, si32_dw - si32_dw/2, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    return mat_padded;
}

cv::Mat YoloPreprocessor::normalizeAndConvert(const cv::Mat& mat_padded) const {
    cv::Mat mat_float;
    mat_padded.convertTo(mat_float, CV_32FC3, 1.0f / 255.0f);
    cv::cvtColor(mat_float, mat_float, cv::COLOR_BGR2RGB); // YOLO expects RGB
    return mat_float;
}

void YoloPreprocessor::hwcToChw(const cv::Mat& mat_float, cv::Mat& mat_chw) const {
    int si32_channels = 3;
    int si32_spatial_size = m_si32_target_width * m_si32_target_height;
    
    std::vector<cv::Mat> v_channels(si32_channels);
    cv::split(mat_float, v_channels);
    
    mat_chw.create(si32_channels, si32_spatial_size, CV_32F);
    for (int c = 0; c < si32_channels; ++c) {
        std::memcpy(mat_chw.ptr<float>(c), v_channels[c].data, si32_spatial_size * sizeof(float));
    }
}

bool YoloPreprocessor::uploadToDevice(const cv::Mat& mat_chw, void* pv_device_buffer, cudaStream_t stream) const {
    size_t ui_size_bytes = m_si32_target_width * m_si32_target_height * 3 * sizeof(float);
    cudaError_t cuda_err = cudaMemcpyAsync(pv_device_buffer, mat_chw.ptr<float>(), ui_size_bytes, cudaMemcpyHostToDevice, stream);

    if (stream) cudaStreamSynchronize(stream);
    else cudaDeviceSynchronize();

    return cuda_err == cudaSuccess;
}

} // namespace trt
