/**
 * @file nvinfer_yolo_parser.cpp
 * @brief Custom bounding box parser implementation for YOLOv8/11/26 in DeepStream 6.0.1.
 * 
 * Extracts raw YOLO tensor outputs and converts them to DeepStream detection structures.
 */

#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include "nvdsinfer_custom_impl.h"

extern "C" bool NvDsInferParseCustomYolo(
    std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
    NvDsInferNetworkInfo const& networkInfo,
    NvDsInferParseDetectionParams const& detectionParams,
    std::vector<NvDsInferObjectDetectionInfo>& objectList
);

extern "C" bool NvDsInferParseCustomYolo(
    std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
    NvDsInferNetworkInfo const& networkInfo,
    NvDsInferParseDetectionParams const& detectionParams,
    std::vector<NvDsInferObjectDetectionInfo>& objectList
) {
    if (outputLayersInfo.empty()) {
        std::cerr << "[YoloParser] Error: No output layers info found!" << std::endl;
        return false;
    }

    // YOLO output tensor (usually "output0" or the first layer)
    const NvDsInferLayerInfo& outputLayer = outputLayersInfo[0];
    
    // Validate output dimensions
    // We expect shape [num_classes + 4, num_boxes] e.g. [84, 8400] for COCO
    if (outputLayer.inferDims.numDims < 2) {
        std::cerr << "[YoloParser] Error: Output layer dimensions " << outputLayer.inferDims.numDims 
                  << " are less than 2!" << std::endl;
        return false;
    }

    int rows = outputLayer.inferDims.d[0]; // num_classes + 4 (84)
    int cols = outputLayer.inferDims.d[1]; // num_boxes (8400)
    
    // In case the dimension order is transposed in the engine
    if (rows > cols) {
        std::swap(rows, cols);
    }
    
    const float* buffer = (const float*)outputLayer.buffer;
    const int num_classes = rows - 4; // e.g. 80
    const int num_boxes = cols;       // e.g. 8400

    // Cache-friendly pre-computation of max class scores
    // By iterating rows in the outer loop, we achieve contiguous memory access
    // and eliminate ~600,000 L1 cache misses per frame.
    std::vector<float> max_class_score(num_boxes, -1.0f);
    std::vector<int> max_class_id(num_boxes, -1);

    for (int c = 0; c < num_classes; ++c) {
        const float* class_row = buffer + (4 + c) * num_boxes;
        for (int i = 0; i < num_boxes; ++i) {
            float score = class_row[i];
            if (score > max_class_score[i]) {
                max_class_score[i] = score;
                max_class_id[i] = c;
            }
        }
    }

    for (int i = 0; i < num_boxes; ++i) {
        int class_id = max_class_id[i];
        float score = max_class_score[i];

        // Safely look up threshold from detectionParams (or fall back to 0.25f)
        float thresh = (class_id >= 0 && class_id < (int)detectionParams.perClassThreshold.size()) 
                       ? detectionParams.perClassThreshold[class_id] 
                       : 0.25f;

        // Apply confidence threshold filter
        if (score >= thresh) {
            // Read box center coordinates and dimensions
            float cx = buffer[0 * num_boxes + i];
            float cy = buffer[1 * num_boxes + i];
            float w = buffer[2 * num_boxes + i];
            float h = buffer[3 * num_boxes + i];

            // Convert center format (cx, cy, w, h) to top-left corner format (x1, y1, w, h)
            float x1 = cx - w / 2.0f;
            float y1 = cy - h / 2.0f;

            // Clip boundaries to fit within input network dimensions
            x1 = std::max(0.0f, std::min(x1, (float)networkInfo.width - 1.0f));
            y1 = std::max(0.0f, std::min(y1, (float)networkInfo.height - 1.0f));
            float x2 = std::max(0.0f, std::min(x1 + w, (float)networkInfo.width - 1.0f));
            float y2 = std::max(0.0f, std::min(y1 + h, (float)networkInfo.height - 1.0f));
            
            w = x2 - x1;
            h = y2 - y1;

            if (w > 0 && h > 0) {
                NvDsInferObjectDetectionInfo object;
                object.classId = max_class_id[i];
                object.left = x1;
                object.top = y1;
                object.width = w;
                object.height = h;
                object.detectionConfidence = max_class_score[i];
                objectList.push_back(object);
            }
        }
    }
    
    return true;
}

// Register the custom parser function for DeepStream's nvinfer
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseCustomYolo);
