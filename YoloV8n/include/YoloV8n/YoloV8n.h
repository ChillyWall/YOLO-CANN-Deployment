#pragma once

#include <acl_wrapper/common.h>
#include <acl_wrapper/Inference.h>
#include <acl_wrapper/logger.h>
#include <acl_wrapper/Processor.h>

#include <opencv2/opencv.hpp>

struct YoloDetectResult {
    int class_id;
    float confidence;
    cv::Rect box;
};

class YoloV8nCANN {
public:
    YoloV8nCANN(std::string onnx_path, std::string om_path, ACLLogger& logger,
                bool always_rebuild = false);
    ~YoloV8nCANN() noexcept;

    std::vector<YoloDetectResult> infer(const cv::Mat& input);
    cv::Mat visualize(const cv::Mat& input,
                      const std::vector<YoloDetectResult>& results);

private:
    std::string onnx_path;
    std::string om_path;

    ACLModel model;
    std::unique_ptr<ACLInference> inference;

    float* input_buffer;
    float* output_buffer;

    size_t input_size;
    size_t output_size;

    void* device_input;
    void* device_output;

    std::vector<std::string> labels;

    void read_labels(const std::string& file_path);
    void set_tensor_addresses();
    void preprocess(const cv::Mat& input);
    std::vector<YoloDetectResult> decode_output();
    void apply_nms(std::vector<YoloDetectResult>& results,
                   float iou_threshold = 0.45f);
    void apply_deletterbox(std::vector<YoloDetectResult>& results);
    std::vector<YoloDetectResult> postprocess();
    void InputData();
    void OutputData();
};