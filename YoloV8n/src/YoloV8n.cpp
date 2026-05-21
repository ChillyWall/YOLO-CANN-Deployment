#include <acl/acl.h>
#include <fmt/format.h>
#include <iostream>
#include <memory>

#include "acl_wrapper/ModelBuilder.h"

#include "YoloV8n/YoloV8n.h"

using InputImg = TensorSpec<640, 640, 3>;
using OutputRes = TensorSpec<84, 8400>;
using Mean = FloatArraySpec<0.f, 0.f, 0.f>;
using Std = FloatArraySpec<1.f, 1.f, 1.f>;
using ChannelMap = ChannelMapSpec<2, 1, 0>;

using YoloV8nProcessor =
    ConvertHWC2CHWAndNormalize<InputImg, Mean, Std, ChannelMap>;

using InputSize = TensorSpec<1920, 1080>;
using TargetSize = TensorSpec<640, 640>;

// ---------------------------------------------------------------------------
// Constructor / Destructor
// ---------------------------------------------------------------------------
YoloV8nCANN::YoloV8nCANN(std::string onnx_path, std::string om_path,
                         ACLLogger& logger, bool always_rebuild)
    : onnx_path(onnx_path),
      om_path(om_path),
      input_buffer(nullptr),
      output_buffer(nullptr),
      device_input(nullptr),
      device_output(nullptr) {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(fmt::format("aclInit failed: {}", ret));
    }
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        aclFinalize();
        throw std::runtime_error(fmt::format("aclrtSetDevice failed: {}", ret));
    }

    ACLModelBuilder builder(logger);
    if (always_rebuild || !(model = builder.loadFromOM(om_path)).valid()) {
        model = builder.buildFromONNX(onnx_path, om_path);
    }

    inference = std::make_unique<ACLInference>(model);

    set_tensor_addresses();

    read_labels(std::string(PACKAGE_ROOT_DIR) + "/config/labels.yml");

    std::cout << fmt::format(
                     "Model initialized:\nONNX: {}\nOM: {}\nAlways rebuild: {}",
                     onnx_path, om_path, always_rebuild ? "True" : "False")
              << std::endl;
}

YoloV8nCANN::~YoloV8nCANN() noexcept {
    inference.reset();
    if (model.id != 0) {
        if (model.desc) {
            aclmdlDestroyDesc(model.desc);
        }
        aclmdlUnload(model.id);
    }
    if (input_buffer)
        aclrtFreeHost(input_buffer);
    if (output_buffer)
        aclrtFreeHost(output_buffer);
    if (device_input)
        aclrtFree(device_input);
    if (device_output)
        aclrtFree(device_output);
    aclrtResetDevice(0);
    aclFinalize();
}

// ---------------------------------------------------------------------------
// Tensor address binding
// ---------------------------------------------------------------------------
void YoloV8nCANN::set_tensor_addresses() {
    input_size = sizeof(float) * InputImg::total_size();

    aclrtMallocHost((void**) &input_buffer, input_size);
    aclrtMalloc(&device_input, input_size, ACL_MEM_MALLOC_HUGE_FIRST);
    bool ret = inference->set_tensor_address("images", device_input);
    if (!ret) {
        throw std::runtime_error(fmt::format("set_tensor_address failed: {}", ret));
    }

    output_size = sizeof(float) * OutputRes::total_size();

    aclrtMallocHost((void**) &output_buffer, output_size);
    aclrtMalloc(&device_output, output_size, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = inference->set_tensor_address("/model.22/Concat_3:0:output0", device_output);
    if (!ret) {
        throw std::runtime_error(fmt::format("set_tensor_address failed: {}", ret));
    }
}

// ---------------------------------------------------------------------------
// Labels
// ---------------------------------------------------------------------------
void YoloV8nCANN::read_labels(const std::string& labels_path) {
    cv::FileStorage fs(labels_path, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        throw std::runtime_error(
            fmt::format("File not found: {}", labels_path));
    }

    cv::FileNode node = fs["labels"];
    if (node.isSeq()) {
        labels.clear();
        labels.reserve(node.size());
        for (const auto& label : node) {
            labels.push_back((std::string) label);
        }
    } else {
        throw std::runtime_error(
            fmt::format("Invalid format in labels file: {}", labels_path));
    }
}

// ---------------------------------------------------------------------------
// Preprocessing
// ---------------------------------------------------------------------------
void YoloV8nCANN::preprocess(const cv::Mat& input) {
    cv::Mat resized = LetterBox<InputSize, TargetSize>::process(input);
    YoloV8nProcessor::process(resized, input_buffer);
}

// ---------------------------------------------------------------------------
// Data transfer helpers
// ---------------------------------------------------------------------------
void YoloV8nCANN::InputData() {
    aclrtMemcpyAsync(device_input, input_size, input_buffer, input_size,
                     ACL_MEMCPY_HOST_TO_DEVICE, inference->get_stream());
}

void YoloV8nCANN::OutputData() {
    aclrtMemcpyAsync(output_buffer, output_size, device_output, output_size,
                     ACL_MEMCPY_DEVICE_TO_HOST, inference->get_stream());
}

// ---------------------------------------------------------------------------
// Decode raw [84, 8400] output → candidate detections
// ---------------------------------------------------------------------------
std::vector<YoloDetectResult> YoloV8nCANN::decode_output() {
    std::vector<YoloDetectResult> results;
    results.reserve(50);
    constexpr int COLS = OutputRes::dims()[1];
    constexpr int ROWS = OutputRes::dims()[0];

#pragma omp parallel
    {
        std::vector<YoloDetectResult> local_results;
        local_results.reserve(10);

#pragma omp for nowait
        for (size_t i = 0; i < COLS; ++i) {
            float max_score = 0;
            int class_id = -1;
            for (size_t j = 4; j < ROWS; ++j) {
                float s = output_buffer[j * COLS + i];
                if (s > max_score) {
                    max_score = s;
                    class_id = j - 4;
                }
            }
            if (max_score > 0.25f) {
                float x_center = output_buffer[0 * COLS + i];
                float y_center = output_buffer[1 * COLS + i];
                float width = output_buffer[2 * COLS + i];
                float height = output_buffer[3 * COLS + i];
                cv::Rect box(x_center - width / 2, y_center - height / 2, width,
                             height);
                local_results.push_back({class_id, max_score, box});
            }
        }

#pragma omp critical
        {
            results.insert(results.end(), local_results.begin(),
                           local_results.end());
        }
    }

    return results;
}

// ---------------------------------------------------------------------------
// NMS
// ---------------------------------------------------------------------------
static inline float calculate_iou(const cv::Rect& a, const cv::Rect& b) {
    float inter_area = (a & b).area();
    if (inter_area <= 0)
        return 0.f;
    return inter_area / static_cast<float>(a.area() + b.area() - inter_area);
}

void YoloV8nCANN::apply_nms(std::vector<YoloDetectResult>& candidates,
                            float iou_threshold) {
    if (candidates.empty())
        return;

    std::sort(candidates.begin(), candidates.end(),
              [](const YoloDetectResult& a, const YoloDetectResult& b) {
                  return a.confidence > b.confidence;
              });

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i].confidence < 0)
            continue;

        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (candidates[j].confidence < 0)
                continue;

            if (candidates[i].class_id == candidates[j].class_id) {
                if (calculate_iou(candidates[i].box, candidates[j].box) >
                    iou_threshold) {
                    candidates[j].confidence = -1.0f;
                }
            }
        }
    }

    std::erase_if(candidates, [](const auto& d) { return d.confidence < 0; });
}

// ---------------------------------------------------------------------------
// DeLetterBox — map detections back to original image coordinates
// ---------------------------------------------------------------------------
void YoloV8nCANN::apply_deletterbox(std::vector<YoloDetectResult>& results) {
    for (auto& res : results) {
        res.box = DeLetterBox<InputSize, TargetSize>::process(res.box);
    }
}

// ---------------------------------------------------------------------------
// Postprocessing pipeline
// ---------------------------------------------------------------------------
std::vector<YoloDetectResult> YoloV8nCANN::postprocess() {
    auto results = decode_output();
    apply_nms(results, 0.45f);
    apply_deletterbox(results);
    return results;
}

// ---------------------------------------------------------------------------
// Visualisation
// ---------------------------------------------------------------------------
cv::Mat YoloV8nCANN::visualize(const cv::Mat& input,
                               const std::vector<YoloDetectResult>& results) {
    cv::Mat image = input.clone();
    for (auto res : results) {
        float score = res.confidence;
        const auto& label = labels[res.class_id];
        std::string label_text = label + " " + cv::format("%.3f", score);

        // --- improved label box rendering (padding + clamp + better contrast) ---
        constexpr int thickness = 2;
        constexpr int fontFace = cv::FONT_HERSHEY_SIMPLEX;
        constexpr double fontScale = 0.6;
        constexpr int textThickness = 1;
        constexpr int padX = 4;
        constexpr int padY = 3;

        int baseLine = 0;
        cv::Size textSize = cv::getTextSize(label_text, fontFace, fontScale,
                                            textThickness, &baseLine);

        // bbox
        cv::rectangle(image, res.box.tl(), res.box.br(),
                      cv::Scalar(251, 81, 163), thickness, cv::LINE_AA);

        // place label above the box if possible, otherwise inside the box
        int x = std::clamp(res.box.x, 0, image.cols - 1);
        int yTop = res.box.y - (textSize.height + baseLine + 2 * padY);
        bool drawAbove = (yTop >= 0);

        int y = drawAbove ? yTop : std::clamp(res.box.y, 0, image.rows - 1);

        // background rectangle (clamped to image)
        int bgW = textSize.width + 2 * padX;
        int bgH = textSize.height + baseLine + 2 * padY;
        int x2 = std::min(x + bgW, image.cols);
        int y2 = std::min(y + bgH, image.rows);
        cv::Rect bgRect(cv::Point(x, y), cv::Point(x2, y2));

        // if we're too close to the right/bottom edge, shift left/up
        if (bgRect.width < bgW) {
            int newX = std::max(0, x - (bgW - bgRect.width));
            x = newX;
        }
        if (bgRect.height < bgH) {
            int newY = std::max(0, y - (bgH - bgRect.height));
            y = newY;
        }
        x2 = std::min(x + bgW, image.cols);
        y2 = std::min(y + bgH, image.rows);
        bgRect = cv::Rect(cv::Point(x, y), cv::Point(x2, y2));

        // background + text
        const cv::Scalar bgColor(125, 40, 81);
        const cv::Scalar textColor(253, 245, 250); // brighter for contrast
        cv::rectangle(image, bgRect, bgColor, cv::FILLED, cv::LINE_AA);

        // Text baseline point
        cv::Point textOrg(x + padX, y + padY + textSize.height);
        cv::putText(image, label_text, textOrg, fontFace, fontScale,
                    textColor, textThickness, cv::LINE_AA);
    }
    return image;
}

// ---------------------------------------------------------------------------
// Main inference entry point
// ---------------------------------------------------------------------------
std::vector<YoloDetectResult> YoloV8nCANN::infer(const cv::Mat& input) {
    preprocess(input);
    InputData();
    if (!inference->infer()) {
        throw std::runtime_error("Inference failed");
    }
    OutputData();
    aclrtSynchronizeStream(inference->get_stream());
    return postprocess();
}