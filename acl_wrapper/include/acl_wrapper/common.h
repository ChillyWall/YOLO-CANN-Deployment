#pragma once

#include <concepts>
#include <memory>

#include "acllite/AclLiteModel.h"
#include "acllite/AclLiteResource.h"

// ---------------------------------------------------------------------------
// Compile-time tensor / array specs (shared with trt_wrapper)
// ---------------------------------------------------------------------------
template <typename T, typename Image>
concept Processor = requires(const Image& img, float* output) {
    { T::process(img, output) } -> std::same_as<void>;
};

template <size_t... Sizes>
struct TensorSpec {
    static constexpr size_t total_size() {
        size_t size = 1;
        ((size *= Sizes), ...);
        return size;
    }
    static constexpr std::array<size_t, sizeof...(Sizes)> dims() {
        return {Sizes...};
    }
};

template <typename T>
concept TensorSpecType = requires {
    { T::total_size() } -> std::convertible_to<size_t>;
};

template <float... elems>
struct FloatArraySpec {
    static constexpr std::array<float, sizeof...(elems)> values() {
        return {elems...};
    }
};

template <typename T>
concept FloatArraySpecType = requires {
    {
        T::values()
    } -> std::convertible_to<std::array<float, T::values().size()>>;
};

template <typename T>
concept ChannelMapType =
    requires {
        { T::r } -> std::convertible_to<int>;
        { T::g } -> std::convertible_to<int>;
        { T::b } -> std::convertible_to<int>;
        { T::index() } -> std::convertible_to<std::array<int, 3>>;
    } && (T::r >= 0 && T::r < 3) && (T::g >= 0 && T::g < 3) &&
    (T::b >= 0 && T::b < 3);

template <int R, int G, int B>
struct ChannelMapSpec {
    static constexpr int r = R;
    static constexpr int g = G;
    static constexpr int b = B;

    static constexpr std::array<int, 3> index() {
        return {R, G, B};
    }
};

using KeepChannelMap = ChannelMapSpec<0, 1, 2>;

// ---------------------------------------------------------------------------
// ACLModel — lightweight handle for a loaded model, backed by acllite
// ---------------------------------------------------------------------------
struct ACLModel {
    std::unique_ptr<AclLiteModel> acliteModel;
    std::unique_ptr<AclLiteResource> resource;

    ACLModel() = default;
    ACLModel(std::unique_ptr<AclLiteModel>&& model, std::unique_ptr<AclLiteResource>&& res) : acliteModel(std::move(model)), resource(std::move(res)) {}
    ACLModel(const ACLModel& rhs) = delete;
    ACLModel(ACLModel&& rhs) = default;
    ~ACLModel() {
        if (acliteModel) {
            acliteModel->DestroyResource();
        }
    }

    ACLModel& operator=(const ACLModel& rhs) = delete;
    ACLModel& operator=(ACLModel&& rhs) = default;

    bool valid() const { return acliteModel != nullptr; }
};
