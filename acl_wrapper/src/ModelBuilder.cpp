#include <array>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>

#include "acllite/AclLiteModel.h"
#include "acllite/AclLiteResource.h"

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
    : m_logger(logger), m_deviceId(deviceId) {}

ACLModelBuilder::~ACLModelBuilder() = default;

ACLModel ACLModelBuilder::loadFromOM(const std::string& omPath) {
    if (!m_initialized) {
        m_resource = std::make_shared<AclLiteResource>(m_deviceId, "", true);
        AclLiteError ret = m_resource->Init();
        if (ret != ACLLITE_OK) {
            m_logger.log("loadFromOM: ACL init failed, error: " +
                         std::to_string(ret));
            return ACLModel();
        }
        m_initialized = true;
    }

    std::ifstream file(omPath, std::ios::binary);
    if (!file.good()) {
        m_logger.log("loadFromOM: file not found: " + omPath);
        return ACLModel();
    }

    auto acliteModel = std::make_shared<AclLiteModel>(omPath);
    AclLiteError ret = acliteModel->Init();
    if (ret != ACLLITE_OK) {
        m_logger.log("AclLiteModel::Init failed for " + omPath +
                     " error: " + std::to_string(ret));
        return ACLModel();
    }

    m_logger.log("Model loaded from " + omPath);
    return {acliteModel, m_resource};
}

ACLModel ACLModelBuilder::buildFromONNX(const std::string& onnxPath,
                                         const std::string& omPath,
                                         ACLBuildConfigFun configFun) {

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
        " --soc_version=Ascend310B4";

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
    if (model.acliteModel) {
        model.acliteModel->DestroyResource();
        model.acliteModel.reset();
    }
    model.resource.reset();
}
