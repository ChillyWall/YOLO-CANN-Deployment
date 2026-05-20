#pragma once

#include <functional>

#include <acl/acl.h>

#include "acl_wrapper/common.h"

// ---------------------------------------------------------------------------
// Config callback — receives modelId + dataset for dynamic-shape config
// (e.g. aclmdlSetDynamicBatchSize before each inference)
// ---------------------------------------------------------------------------
using ACLInferConfigFun =
    std::function<void(uint32_t modelId, aclmdlDataset* input)>;

// ---------------------------------------------------------------------------
// ACLInference
//   Wraps model execution – owns the stream, input/output datasets.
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

    /// Register a device pointer for a named input or output tensor.
    /// The size is queried automatically from the model descriptor.
    /// Must be called for every tensor before prepare() or the first infer().
    bool set_tensor_address(const char* name, void* devPtr);

    /// Build the ACL datasets from the registered tensor addresses.
    /// Called automatically on first infer() if not called explicitly.
    bool prepare();

    aclrtStream get_stream() const { return stream; }
    uint32_t get_model_id() const { return model.id; }

    /// Enqueue an asynchronous inference on the stream.
    /// The config callback receives (modelId, inputDataset) for
    /// setting dynamic dimensions before execution.
    bool infer(ACLInferConfigFun configFun = nullptr);

private:
    ACLModel model;       // model id + desc (borrowed from builder)
    aclrtStream stream;   // owned

    // per-tensor bookkeeping (name → device ptr)
    struct TensorBinding {
        std::string name;
        void* devPtr = nullptr;
        size_t size = 0;
        bool isInput = false;
    };
    std::vector<TensorBinding> bindings;

    // ACL datasets (built once in prepare())
    ACLPtr<aclmdlDataset> inputDataset;
    ACLPtr<aclmdlDataset> outputDataset;

    bool prepared = false;
}; 