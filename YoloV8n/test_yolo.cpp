#include <filesystem>

#include <opencv2/opencv.hpp>
#include <fmt/format.h>

#include <YoloV8n/YoloV8n.h>
#include <camera.h>

namespace fs = std::filesystem;\

using namespace yolo;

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

    Camera cam;
    
    std::cout << fmt::format("Camera initialized with ID: {}", cam.get_camera_id())
              << std::endl;

    for (;;) {
        cv::Mat frame = cam.read_frame();
        if (frame.empty()) {
            std::cerr << "Failed to read frame from camera." << std::endl;
            break;
        }
        std::vector<YoloDetectResult> results = yolo.infer<TensorSpec<1280, 720>>(frame);

        cv::Mat visualized = yolo.visualize(frame, results);

        cv::imshow("YOLOv8n Detection Result", visualized);
        if (cv::waitKey(1) == 27) { // Exit on 'ESC' key
            break;
        }
    }

    return 0;
}