#pragma once

#include <functional>
#include <vector>
#include <string>

#include "acllite/AclLiteType.h"

#include "acl_wrapper/common.h"

// ---------------------------------------------------------------------------
// Config callback — receives modelId + dataset for dynamic-shape config
// (e.g. aclmdlSetDynamicBatchSize before each inference)
// ---------------------------------------------------------------------------
using ACLInferConfigFun =
    std::function<void(uint32_t modelId, aclmdlDataset* input)>;

// ---------------------------------------------------------------------------
// ACLInference
//   Wraps model execution — backed by AclLiteModel.
//   Mirrors TRTInference:
//     set_tensor_address  ↔  set_tensor_address
//     infer               ↔  infer
//     get_stream          ↔  get_stream
// ---------------------------------------------------------------------------
class ACLInference {
public:
    ACLInference() = delete;

    explicit ACLInference(const ACLModel& model);
    ~ACLInference();

    ACLInference(const ACLInference&) = delete;
    ACLInference& operator=(const ACLInference&) = delete;
    ACLInference(ACLInference&&) noexcept = delete;
    ACLInference& operator=(ACLInference&&) noexcept = delete;

    /// Register a host pointer for a named input or output tensor.
    /// Must be called for every tensor before prepare() or the first infer().
    bool set_tensor_address(const char* name, void* devPtr);

    /// No-op in acllite backend (kept for API compatibility).
    bool prepare();

    void* get_stream() const { return nullptr; }
    uint32_t get_model_id() const { return 0; }

    /// Execute inference synchronously via AclLiteModel.
    /// Handles H2D copy, model execution, and D2H copy internally.
    bool infer(ACLInferConfigFun configFun = nullptr);

private:
    ACLModel model;

    // per-tensor bookkeeping (name → host ptr)
    struct TensorBinding {
        std::string name;
        void* devPtr = nullptr;
        size_t size = 0;
        bool isInput = false;
    };
    std::vector<TensorBinding> bindings;

    bool prepared = false;
};
