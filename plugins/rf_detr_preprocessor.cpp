#include "rf_detr_preprocessor.hpp"
#include <iostream>

namespace trt {

RFDetrPreprocessor::RFDetrPreprocessor(int target_width, int target_height) 
    : m_target_width(target_width), m_target_height(target_height) {}

bool RFDetrPreprocessor::process(const Frame& frame, void* device_buffer, cudaStream_t stream) {
    if (frame.image.empty() || !device_buffer) return false;

    float r = std::min((float)m_target_width / frame.image.cols, (float)m_target_height / frame.image.rows);
    int new_unpad_w = std::round(frame.image.cols * r);
    int new_unpad_h = std::round(frame.image.rows * r);

    cv::Mat resized;
    cv::resize(frame.image, resized, cv::Size(new_unpad_w, new_unpad_h), 0, 0, cv::INTER_LINEAR);

    int dw = m_target_width - new_unpad_w;
    int dh = m_target_height - new_unpad_h;
    
    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, dh/2, dh - dh/2, dw/2, dw - dw/2, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    cv::Mat blob = cv::dnn::blobFromImage(padded, 1.0f / 255.0f, cv::Size(m_target_width, m_target_height), cv::Scalar(), true, false, CV_32F);

    size_t size_bytes = m_target_width * m_target_height * 3 * sizeof(float);
    cudaError_t err = cudaMemcpyAsync(device_buffer, blob.ptr<float>(), size_bytes, cudaMemcpyHostToDevice, stream);

    if (stream) cudaStreamSynchronize(stream);
    else cudaDeviceSynchronize();

    return err == cudaSuccess;
}

} // namespace trt
