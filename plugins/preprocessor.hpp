#pragma once
#include "../core/interfaces.hpp"


namespace trt {

class RFDetrPreprocessor : public IPreprocessor {
public:
    RFDetrPreprocessor(int target_width = 640, int target_height = 640);
    ~RFDetrPreprocessor() override = default;

    bool process(const Frame& frame, void* device_buffer, cudaStream_t stream = nullptr) override;

private:
    int m_target_width;
    int m_target_height;
};

} // namespace trt
