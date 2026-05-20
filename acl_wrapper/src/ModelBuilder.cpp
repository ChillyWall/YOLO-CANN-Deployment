#include <array>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>

#include <acl/acl.h>

#include "acl_wrapper/ModelBuilder.h"

// ---------------------------------------------------------------------------
// Helper: run a shell command and capture stdout
// ---------------------------------------------------------------------------
static std::string runCommand(const std::string& cmd) {
    std::array<char, 256> buffer;
    std::string result;
    std::unique_ptr<FILE, decltype(&pclose)> pipe(popen(cmd.c_str(), "r"),
                                                   pclose);
    if (!pipe)
        return "";
    while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
        result += buffer.data();
    }
    return result;
}

// ---------------------------------------------------------------------------
// ACLModelBuilder
// ---------------------------------------------------------------------------
ACLModelBuilder::ACLModelBuilder(ACLLogger& logger, int32_t deviceId)
    : m_logger(logger), m_deviceId(deviceId), m_initialized(false) {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        m_logger.log("aclInit failed: " + std::to_string(ret));
        return;
    }
    ret = aclrtSetDevice(m_deviceId);
    if (ret != ACL_SUCCESS) {
        m_logger.log("aclrtSetDevice(" + std::to_string(m_deviceId) +
                     ") failed: " + std::to_string(ret));
        aclFinalize();
        return;
    }
    m_initialized = true;
    m_logger.log("ACL initialized, device " + std::to_string(m_deviceId));
}

ACLModelBuilder::~ACLModelBuilder() {
    if (m_initialized) {
        aclrtResetDevice(m_deviceId);
        aclFinalize();
    }
}

ACLModel ACLModelBuilder::loadFromOM(const std::string& omPath) {
    ACLModel model;
    if (!m_initialized) {
        m_logger.log("loadFromOM: ACL not initialized");
        return model;
    }

    std::ifstream file(omPath, std::ios::binary);
    if (!file.good()) {
        m_logger.log("loadFromOM: file not found: " + omPath);
        return model;
    }

    aclError ret = aclmdlLoadFromFile(omPath.c_str(), &model.id);
    if (ret != ACL_SUCCESS) {
        m_logger.log("aclmdlLoadFromFile failed for " + omPath +
                     " error: " + std::to_string(ret));
        return model;
    }

    model.desc = aclmdlCreateDesc();
    ret = aclmdlGetDesc(model.desc, model.id);
    if (ret != ACL_SUCCESS) {
        m_logger.log("aclmdlGetDesc failed: " + std::to_string(ret));
        aclmdlUnload(model.id);
        aclmdlDestroyDesc(model.desc);
        model.id = 0;
        model.desc = nullptr;
        return model;
    }

    m_logger.log("Model loaded from " + omPath);
    return model;
}

ACLModel ACLModelBuilder::buildFromONNX(const std::string& onnxPath,
                                         const std::string& omPath,
                                         ACLBuildConfigFun configFun) {
    if (!m_initialized) {
        m_logger.log("buildFromONNX: ACL not initialized");
        return {};
    }

    // atc --output takes a prefix; it produces <prefix>.om
    std::string atcOutputPrefix = omPath;
    if (atcOutputPrefix.ends_with(".om")) {
        atcOutputPrefix.resize(atcOutputPrefix.size() - 3);
    }

    // Default SOC version; override via configFun if needed
    std::string atcArgs =
        "--model=" + onnxPath +
        " --output=" + atcOutputPrefix +
        " --framework=5" +     // 5 = ONNX
        " --soc_version=Ascend310P3";

    if (configFun) {
        configFun(atcArgs);
    }

    // Use atc from CANN bin directory (requires CANN env setup)
    std::string cmd = "atc " + atcArgs + " 2>&1";
    m_logger.log("Running: " + cmd);

    std::string output = runCommand(cmd);
    m_logger.log("atc output: " + output);

    // atc produces <atcOutputPrefix>.om — rename if user wanted a different name
    std::string producedOm = atcOutputPrefix + ".om";
    if (producedOm != omPath) {
        std::rename(producedOm.c_str(), omPath.c_str());
    }

    return loadFromOM(omPath);
}

void ACLModelBuilder::unload(ACLModel& model) {
    if (model.desc) {
        aclmdlDestroyDesc(model.desc);
        model.desc = nullptr;
    }
    if (model.id != 0) {
        aclmdlUnload(model.id);
        model.id = 0;
    }
}