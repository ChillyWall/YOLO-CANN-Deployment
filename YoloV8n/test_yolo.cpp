#include <fmt/format.h>
#include <filesystem>

#include <opencv2/opencv.hpp>

#include <YoloV8n/YoloV8n.h>

namespace fs = std::filesystem;

int main() {
    cv::FileStorage config(fs::path(PACKAGE_ROOT_DIR) / "config/config.yml",
                           cv::FileStorage::READ);
    std::string onnxModelPath =
        fs::path(PROJECT_SOURCE_DIR) / std::string(config["onnx_path"]);
    std::string omPath =
        fs::path(PROJECT_SOURCE_DIR) / std::string(config["om_path"]);
    int alwaysRebuild = config["always_rebuild"];

    std::cout << fmt::format("always_rebuild: {}", alwaysRebuild) << std::endl;

    ACLLogger logger;
    YoloV8nCANN yolo(onnxModelPath, omPath, logger, alwaysRebuild);

    std::string imagePath =
        fs::path(PACKAGE_ROOT_DIR) / "images" / "image.png";
    cv::Mat frame = cv::imread(imagePath);
    if (frame.empty()) {
        throw std::runtime_error(
            fmt::format("Failed to load image: {}", imagePath));
    }

    auto res = yolo.infer(frame);
    cv::Mat res_img = yolo.visualize(frame, res);
    cv::imwrite(fs::path(PACKAGE_ROOT_DIR) / "images" / "result.png", res_img);

    std::cout << fmt::format("Result saved to result.png ({} detections)",
                             res.size())
              << std::endl;

    return 0;
}