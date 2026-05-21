#pragma once

#include <functional>
#include <string>

#include "acllite/AclLiteResource.h"

#include "acl_wrapper/common.h"
#include "acl_wrapper/logger.h"

// ---------------------------------------------------------------------------
// Callback for configuring the build (e.g. atc extra args, precision flags)
// ---------------------------------------------------------------------------
using ACLBuildConfigFun = std::function<void(std::string& atcArgs)>;

// ---------------------------------------------------------------------------
// ACLModelBuilder
//   Pure model builder — manages ACL resource lifecycle.
//   Mirrors TRTModelBuilder:
//     loadFromOM     ↔  loadFromPlan
//     buildFromONNX  ↔  buildFromOnnx   (calls atc CLI, then loads .om)
// ---------------------------------------------------------------------------
class ACLModelBuilder {
public:
    ACLModelBuilder(ACLLogger& logger, int32_t deviceId = 0);
    ~ACLModelBuilder();

    ACLModelBuilder(const ACLModelBuilder&) = delete;
    ACLModelBuilder& operator=(const ACLModelBuilder&) = delete;

    /// Load a pre-built .om (offline model) file.
    ACLModel loadFromOM(const std::string& omPath);

    /// Convert ONNX → OM via atc, save to omPath, then load.
    ACLModel buildFromONNX(const std::string& onnxPath,
                           const std::string& omPath,
                           ACLBuildConfigFun configFun = nullptr);

    /// Unload a previously loaded model.
    void unload(ACLModel& model);

private:
    ACLLogger& m_logger;
    int32_t m_deviceId;
    std::shared_ptr<AclLiteResource> m_resource;
    bool m_initialized = false;
};
