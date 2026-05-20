find_package( REQUIRED)
find_package(OpenCV REQUIRED)

add_library(acl_wrapper STATIC src/ModelBuilder.cpp)
target_include_directories(acl_wrapper PUBLIC include)
target_link_libraries(
    acl_wrapper
    PUBLIC  ${OpenCV_LIBS}
)