#pragma once

#include "acl_wrapper/common.h"

class ACLInference {
public:
    ACLInference() = delete;

    explicit ACLInference(ACLModel&& model);
    ~ACLInference();

    ACLInference(const ACLInference&) = delete;
    ACLInference& operator=(const ACLInference&) = delete;
    ACLInference(ACLInference&&) noexcept = delete;
    ACLInference& operator=(ACLInference&&) noexcept = delete;

    /// Allocate NPU device memory for the input tensor.
    void allocateInput(size_t size);

    /// Execute inference. Copies hostInput to NPU, executes, copies output
    /// to hostOutput (host memory).
    bool infer(const void* hostInput, size_t inputSize,
               void* hostOutput, size_t outputSize);

private:
    ACLModel model_;
    void* npuInput_ = nullptr;
    size_t inputSize_ = 0;
};
