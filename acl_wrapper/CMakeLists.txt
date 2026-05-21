set(ASCEND_INCLUDE_DIR ${ASCEND_CANN_PACKAGE_PATH}/include)
set(ASCEND_LIB_DIR ${ASCEND_CANN_PACKAGE_PATH}/lib64 ${ASCEND_CANN_PACKAGE_PATH}/lib64/plugin)
set(ACLLITE_INCLUDE_DIR ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/thirdpart/include)
set(ACLLITE_LIB_DIR ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/thirdpart/lib)
find_package(fmt REQUIRED)
find_package(OpenCV REQUIRED)

add_library(acl_wrapper SHARED src/ModelBuilder.cpp src/Inference.cpp)
target_include_directories(acl_wrapper PUBLIC include ${ASCEND_INCLUDE_DIR} ${ACLLITE_INCLUDE_DIR})
target_link_directories(acl_wrapper PUBLIC ${ASCEND_LIB_DIR} ${ACLLITE_LIB_DIR})
target_compile_definitions(acl_wrapper PUBLIC ENABLE_DVPP_INTERFACE)
target_link_libraries(
    acl_wrapper
    PUBLIC acllite fmt::fmt ${OpenCV_LIBS}
)

include(GNUInstallDirs)

install(TARGETS acl_wrapper)

set_target_properties(
    acl_wrapper
    PROPERTIES
        BUILD_RPATH "${ACLLITE_LIB_DIR}"
        INSTALL_RPATH "${ACLLITE_LIB_DIR}"
)
