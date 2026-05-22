#include <acl/acl.h>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "acllite/AclLiteModel.h"

#include "acl_wrapper/Inference.h"

ACLInference::ACLInference(ACLModel&& m) : model_(std::move(m)) {
    if (!model_.valid()) {
        throw std::runtime_error("ACLInference: invalid model");
    }
}

ACLInference::~ACLInference() {
    if (npuInput_) {
        aclrtFree(npuInput_);
    }
}

void ACLInference::allocateInput(size_t size) {
    inputSize_ = size;
    aclError ret = aclrtMalloc(&npuInput_, size, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error("ACLInference: aclrtMalloc failed");
    }
}

bool ACLInference::infer(const void* hostInput, size_t inputSize,
                          void* hostOutput, size_t outputSize) {
    uint32_t size = static_cast<uint32_t>(inputSize);

    aclError aclRet = aclrtMemcpy(npuInput_, size, hostInput, size,
                                   ACL_MEMCPY_HOST_TO_DEVICE);
    if (aclRet != ACL_SUCCESS) {
        return false;
    }

    model_.acliteModel->CreateInput(npuInput_, size);

    std::vector<InferenceOutput> outputs;
    AclLiteError ret = model_.acliteModel->Execute(outputs);

    model_.acliteModel->DestroyInput();

    if (ret != ACLLITE_OK) {
        return false;
    }

    if (!outputs.empty() && outputs[0].size > 0 && hostOutput) {
        size_t copySize =
            std::min(static_cast<size_t>(outputs[0].size), outputSize);
        std::memcpy(hostOutput, outputs[0].data.get(), copySize);
    }

    return true;
}
