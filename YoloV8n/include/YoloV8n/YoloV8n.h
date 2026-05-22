#pragma once

#include <acl_wrapper/common.h>
#include <acl_wrapper/Inference.h>
#include <acl_wrapper/logger.h>
#include <acl_wrapper/Processor.h>

#include <opencv2/opencv.hpp>

namespace yolo {

struct YoloDetectResult {
    int class_id;
    float confidence;
    cv::Rect box;
};

using TargetSize = TensorSpec<640, 640>;
using InputImg = TensorSpec<640, 640, 3>;
using OutputRes = TensorSpec<84, 8400>;
using Mean = FloatArraySpec<0.f, 0.f, 0.f>;
using Std = FloatArraySpec<1.f, 1.f, 1.f>;
using ChannelMap = ChannelMapSpec<2, 1, 0>;

using YoloV8nProcessor =
    ConvertHWC2CHWAndNormalize<InputImg, Mean, Std, ChannelMap>;

class YoloV8nCANN {
public:
    YoloV8nCANN(std::string onnx_path, std::string om_path, ACLLogger& logger,
                bool always_rebuild = false);
    ~YoloV8nCANN() noexcept;

    template <typename InputImageSize>
    std::vector<YoloDetectResult> infer(const cv::Mat& input) {
        preprocess<InputImageSize>(input);
        if (!inference->infer(input_buffer, input_size,
                              output_buffer, output_size)) {
            throw std::runtime_error("Inference failed");
        }
        return postprocess<InputImageSize>();
    }

    cv::Mat visualize(const cv::Mat& input,
                      const std::vector<YoloDetectResult>& results);

private:
    std::string onnx_path;
    std::string om_path;

    std::unique_ptr<ACLInference> inference;

    float* input_buffer;
    float* output_buffer;

    size_t input_size;
    size_t output_size;

    std::vector<std::string> labels;

    void read_labels(const std::string& file_path);

    template <TensorSpecType InputImageSize>
    void preprocess(const cv::Mat& input) {
        cv::Mat resized = LetterBox<InputImageSize, TargetSize>::process(input);
        YoloV8nProcessor::process(resized, input_buffer);
    }

    std::vector<YoloDetectResult> decode_output();

    void apply_nms(std::vector<YoloDetectResult>& results,
                   float iou_threshold = 0.45f);

    template <TensorSpecType InputImageSize>
    void apply_deletterbox(std::vector<YoloDetectResult>& results) {
        for (auto& res : results) {
            res.box = DeLetterBox<InputImageSize, TargetSize>::process(res.box);
        }
    }

    template <TensorSpecType InputImageSize>
    std::vector<YoloDetectResult> postprocess() {
        auto results = decode_output();
        apply_nms(results, 0.45f);
        apply_deletterbox<InputImageSize>(results);
        return results;
    }
};
}
