find_package(OpenMP REQUIRED)

add_library(yolov8n SHARED src/YoloV8n.cpp)
target_include_directories(yolov8n PUBLIC include)
target_link_libraries(yolov8n PUBLIC acl_wrapper OpenMP::OpenMP_CXX)
target_compile_definitions(
    yolov8n
    PRIVATE PACKAGE_ROOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)