#include <acl/acl.h>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "acllite/AclLiteModel.h"

#include "acl_wrapper/Inference.h"

// ---------------------------------------------------------------------------
// ACLInference
// ---------------------------------------------------------------------------
ACLInference::ACLInference(const ACLModel& m) : model(m) {
    if (!model.valid()) {
        throw std::runtime_error("ACLInference: invalid model");
    }
}

ACLInference::~ACLInference() = default;

bool ACLInference::set_tensor_address(const char* name, void* devPtr) {
    if (prepared) {
        return false;
    }

    // convention: first binding is the model input, subsequent are outputs
    bool isInput = bindings.empty();
    size_t tensorSize = 0;

    if (isInput) {
        tensorSize = model.acliteModel->GetModelInputSize(0);
    }

    bindings.push_back({name, devPtr, tensorSize, isInput});
    return true;
}

bool ACLInference::prepare() {
    prepared = true;
    return true;
}

bool ACLInference::infer(ACLInferConfigFun configFun) {
    if (!prepared) {
        prepare();
    }

    // Find input binding (first registered)
    void* hostInputPtr = nullptr;
    size_t inputSize = 0;

    for (const auto& b : bindings) {
        if (b.isInput) {
            hostInputPtr = b.devPtr;
            inputSize = b.size;
            break;
        }
    }

    if (!hostInputPtr || inputSize == 0) {
        return false;
    }

    // Allocate host-accessible memory and copy data.
    // On ACL_DEVICE, host and device share physical memory so this works.
    void* deviceInput = nullptr;
    aclError aclRet = aclrtMallocHost(&deviceInput, inputSize);
    if (aclRet != ACL_SUCCESS) {
        return false;
    }
    std::memcpy(deviceInput, hostInputPtr, inputSize);

    // Create model input from device memory
    AclLiteError ret = model.acliteModel->CreateInput(
        deviceInput, static_cast<uint32_t>(inputSize));
    if (ret != ACLLITE_OK) {
        aclrtFreeHost(deviceInput);
        return false;
    }

    // Execute inference (outputs are copied to host by acllite internally)
    std::vector<InferenceOutput> outputs;
    ret = model.acliteModel->Execute(outputs);
    if (ret != ACLLITE_OK) {
        model.acliteModel->DestroyInput();
        aclrtFreeHost(deviceInput);
        return false;
    }

    // Clean up input dataset and device memory
    model.acliteModel->DestroyInput();
    aclrtFreeHost(deviceInput);

    // Copy each output to the corresponding registered output pointer
    size_t outputIdx = 0;
    for (const auto& b : bindings) {
        if (b.isInput)
            continue;
        if (outputIdx >= outputs.size())
            break;
        size_t outSize = static_cast<size_t>(outputs[outputIdx].size);
        if (outSize > 0 && b.devPtr) {
            std::memcpy(b.devPtr, outputs[outputIdx].data.get(), outSize);
        }
        ++outputIdx;
    }

    return true;
}
