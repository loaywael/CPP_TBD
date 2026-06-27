/**
 * @file preprocessor.cpp
 * @brief CenterNet Preprocessor component implementation using OpenCV dnn for letterbox blob generation.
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

#include "preprocessor.hpp"
#include <iostream>
#include <vector>

namespace trt {

CenterNetPreprocessor::CenterNetPreprocessor(int si32_target_width, int si32_target_height) 
    : m_si32_target_width(si32_target_width), m_si32_target_height(si32_target_height) {}

bool CenterNetPreprocessor::process(const Frame& frame_input, void* pv_device_buffer, cudaStream_t stream) {
    if (frame_input.mat_image.empty() || !pv_device_buffer) return false;

    float fp32_ratio = std::min((float)m_si32_target_width / frame_input.mat_image.cols, (float)m_si32_target_height / frame_input.mat_image.rows);
    int si32_new_unpad_w = std::round(frame_input.mat_image.cols * fp32_ratio);
    int si32_new_unpad_h = std::round(frame_input.mat_image.rows * fp32_ratio);

    cv::Mat mat_resized;
    cv::resize(frame_input.mat_image, mat_resized, cv::Size(si32_new_unpad_w, si32_new_unpad_h), 0, 0, cv::INTER_LINEAR);

    int si32_dw = m_si32_target_width - si32_new_unpad_w;
    int si32_dh = m_si32_target_height - si32_new_unpad_h;
    
    cv::Mat mat_padded;
    cv::copyMakeBorder(mat_resized, mat_padded, si32_dh/2, si32_dh - si32_dh/2, si32_dw/2, si32_dw - si32_dw/2, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    cv::Mat mat_float;
    mat_padded.convertTo(mat_float, CV_32FC3, 1.0f / 255.0f);
    cv::cvtColor(mat_float, mat_float, cv::COLOR_BGR2RGB); // swapRB=true

    int si32_channels = 3;
    int si32_spatial_size = m_si32_target_width * m_si32_target_height;
    
    std::vector<cv::Mat> v_channels(si32_channels);
    cv::split(mat_float, v_channels);
    
    cv::Mat mat_chw(si32_channels, si32_spatial_size, CV_32F);
    for (int c = 0; c < si32_channels; ++c) {
        std::memcpy(mat_chw.ptr<float>(c), v_channels[c].data, si32_spatial_size * sizeof(float));
    }

    float* fp32_ptr = mat_chw.ptr<float>();
    
    float fp32_mean[3] = {0.485f, 0.456f, 0.406f};
    float fp32_std[3]  = {0.229f, 0.224f, 0.225f};

    for (int c = 0; c < si32_channels; ++c) {
        float* fp32_channel_ptr = fp32_ptr + c * si32_spatial_size;
        float m = fp32_mean[c];
        float s = fp32_std[c];
        for (int i = 0; i < si32_spatial_size; ++i) {
            fp32_channel_ptr[i] = (fp32_channel_ptr[i] - m) / s;
        }
    }

    size_t ui_size_bytes = m_si32_target_width * m_si32_target_height * 3 * sizeof(float);
    cudaError_t cuda_err = cudaMemcpyAsync(pv_device_buffer, fp32_ptr, ui_size_bytes, cudaMemcpyHostToDevice, stream);

    if (stream) cudaStreamSynchronize(stream);
    else cudaDeviceSynchronize();

    return cuda_err == cudaSuccess;
}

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

    cv::Mat mat_float;
    mat_padded.convertTo(mat_float, CV_32FC3, 1.0f / 255.0f);
    cv::cvtColor(mat_float, mat_float, cv::COLOR_BGR2RGB); // swapRB=true

    int si32_channels = 3;
    int si32_spatial_size = m_si32_target_width * m_si32_target_height;
    
    std::vector<cv::Mat> v_channels(si32_channels);
    cv::split(mat_float, v_channels);
    
    cv::Mat mat_chw(si32_channels, si32_spatial_size, CV_32F);
    for (int c = 0; c < si32_channels; ++c) {
        std::memcpy(mat_chw.ptr<float>(c), v_channels[c].data, si32_spatial_size * sizeof(float));
    }

    size_t ui_size_bytes = si32_spatial_size * 3 * sizeof(float);
    cudaError_t cuda_err = cudaMemcpyAsync(pv_device_buffer, mat_chw.ptr<float>(), ui_size_bytes, cudaMemcpyHostToDevice, stream);

    if (stream) cudaStreamSynchronize(stream);
    else cudaDeviceSynchronize();

    return cuda_err == cudaSuccess;
}

} // namespace trt
