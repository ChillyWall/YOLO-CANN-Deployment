set(ASCEND_INCLUDE_DIR ${ASCEND_CANN_PACKAGE_PATH}/include)
set(ASCEND_LIB_DIR ${ASCEND_CANN_PACKAGE_PATH}/lib64 ${ASCEND_CANN_PACKAGE_PATH}/lib64/plugin)
find_package(fmt REQUIRED)
find_package(OpenCV REQUIRED)

add_library(acl_wrapper SHARED src/ModelBuilder.cpp src/Inference.cpp)
target_include_directories(acl_wrapper PUBLIC include ${ASCEND_INCLUDE_DIR})
target_link_directories(acl_wrapper PUBLIC ${ASCEND_LIB_DIR})
target_link_libraries(
    acl_wrapper
    PUBLIC ascendcl fmt::fmt ${OpenCV_LIBS}
)

include(GNUInstallDirs)

install(TARGETS acl_wrapper)
