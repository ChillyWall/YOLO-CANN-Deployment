#include <acl/acl.h>
#include <cstring>
#include <fmt/format.h>
#include <stdexcept>
#include <vector>

#include "acl_wrapper/Inference.h"

// ---------------------------------------------------------------------------
// ACLInference
// ---------------------------------------------------------------------------
ACLInference::ACLInference(const ACLModel& m) : model(m), stream(nullptr) {
    if (!model.valid()) {
        throw std::runtime_error("ACLInference: invalid model");
    }
    aclError ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(
            fmt::format("aclrtCreateStream failed: {}", ret));
    }
}

ACLInference::~ACLInference() {
    // Destroy datasets first (they own the aclDataBuffer wrappers)
    inputDataset.reset();
    outputDataset.reset();
    if (stream) {
        aclrtDestroyStream(stream);
        stream = nullptr;
    }
    // NOTE: model.desc is owned by ACLModelBuilder; do not destroy here.
}

bool ACLInference::set_tensor_address(const char* name, void* devPtr) {
    if (prepared) {
        return false;  // cannot rebind after prepare
    }

    // Determine whether this is an input or output tensor and get its size
    size_t numInputs = aclmdlGetNumInputs(model.desc);
    size_t tensorSize = 0;
    bool isInput = false;

    // Search inputs
    for (size_t i = 0; i < numInputs; ++i) {
        const char* inputName = aclmdlGetInputNameByIndex(model.desc, i);
        if (inputName && std::strcmp(inputName, name) == 0) {
            tensorSize = aclmdlGetInputSizeByIndex(model.desc, i);
            isInput = true;
            break;
        }
    }

    if (!isInput) {
        // Search outputs
        size_t numOutputs = aclmdlGetNumOutputs(model.desc);
        bool found = false;
        for (size_t i = 0; i < numOutputs; ++i) {
            const char* outputName =
                aclmdlGetOutputNameByIndex(model.desc, i);
            if (outputName && std::strcmp(outputName, name) == 0) {
                tensorSize = aclmdlGetOutputSizeByIndex(model.desc, i);
                found = true;
                break;
            }
        }
        if (!found) {
            return false;  // tensor name not found
        }
    }

    bindings.push_back({name, devPtr, tensorSize, isInput});
    return true;
}

bool ACLInference::prepare() {
    if (prepared)
        return true;

    // Create input/output datasets
    aclmdlDataset* rawInput = aclmdlCreateDataset();
    aclmdlDataset* rawOutput = aclmdlCreateDataset();
    if (!rawInput || !rawOutput) {
        if (rawInput)
            aclmdlDestroyDataset(rawInput);
        if (rawOutput)
            aclmdlDestroyDataset(rawOutput);
        return false;
    }

    inputDataset = ACLPtr<aclmdlDataset>(rawInput);
    outputDataset = ACLPtr<aclmdlDataset>(rawOutput);

    for (const auto& b : bindings) {
        // aclCreateDataBuffer wraps an existing device pointer
        // (the buffer does NOT own the memory)
        aclDataBuffer* buf = aclCreateDataBuffer(b.devPtr, b.size);
        if (!buf)
            return false;

        aclError ret = aclmdlAddDatasetBuffer(
            b.isInput ? inputDataset.get() : outputDataset.get(), buf);
        if (ret != ACL_SUCCESS) {
            aclDestroyDataBuffer(buf);
            return false;
        }
    }

    prepared = true;
    return true;
}

bool ACLInference::infer(ACLInferConfigFun configFun) {
    if (!prepared && !prepare()) {
        return false;
    }
    if (configFun) {
        configFun(model.id, inputDataset.get());
    }
    aclError ret = aclmdlExecuteAsync(
        model.id, inputDataset.get(), outputDataset.get(), stream);
    return (ret == ACL_SUCCESS);
}