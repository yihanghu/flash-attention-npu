// Copyright (c) 2026, Minghua Shen.

#ifndef FA950_V3_METADATA_PROVENANCE_HPP
#define FA950_V3_METADATA_PROVENANCE_HPP

// Host-side provenance for scheduler_metadata buffers built by this extension
// (design doc 10.5 decision 6 and 10.9).
//
// Eager forwards read the quantMode field written into the device buffer by the
// AICPU metadata kernel, so the device value remains authoritative outside
// capture (and catches device-side tampering). While a stream is capturing a
// device read is illegal, so capture paths fall back to this process-level
// registry: a buffer is accepted only when it is still the exact storage built
// through GetSchedulerMetadataImpl (weak storage reference alive and equal,
// data_ptr and nbytes matching) and its build-time mode equals the mode of the
// current forward. Unregistered buffers, clones and recycled addresses fail
// closed. The registry stores weak references so metadata lifetimes are not
// extended.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <utility>

#include <torch/extension.h>
#include <c10/core/Storage.h>
#include <c10/util/intrusive_ptr.h>

namespace fa_metadata_provenance {

namespace detail {
constexpr size_t kMaxEntries = 1024;

struct Entry {
    c10::weak_intrusive_ptr<c10::StorageImpl> storage;
    const void* dataPtr = nullptr;
    int64_t nbytes = 0;
    int32_t quantMode = 0;
    uint64_t generation = 0;

    Entry(c10::weak_intrusive_ptr<c10::StorageImpl> weakStorage, const void* ptr, int64_t bytes, int32_t mode,
          uint64_t gen)
        : storage(std::move(weakStorage)), dataPtr(ptr), nbytes(bytes), quantMode(mode), generation(gen)
    {}
};

struct Registry {
    std::mutex mutex;
    std::unordered_map<const void*, Entry> entries;
    std::deque<std::pair<const void*, uint64_t>> order;
    uint64_t nextGeneration = 1;
};

inline Registry& GetRegistry()
{
    static Registry registry;
    return registry;
}
} // namespace detail

// Record a metadata buffer built by GetSchedulerMetadataImpl. Called from
// flash_api.cpp for get_scheduler_metadata, mx_build_scheduler_metadata and
// every internal automatic/metadata-build path.
inline void Record(const at::Tensor& metadata, int32_t quantMode)
{
    if (!metadata.defined()) {
        return;
    }
    const auto storage = metadata.storage();
    const void* dataPtr = metadata.data_ptr();
    const int64_t nbytes = metadata.nbytes();
    auto weakStorage = storage.getWeakStorageImpl();
    auto& registry = detail::GetRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    for (auto it = registry.entries.begin(); it != registry.entries.end();) {
        if (!it->second.storage.lock()) {
            it = registry.entries.erase(it);
        } else {
            ++it;
        }
    }
    while (!registry.order.empty()) {
        const auto& [key, generation] = registry.order.front();
        auto it = registry.entries.find(key);
        if (it == registry.entries.end() || it->second.generation != generation) {
            registry.order.pop_front();
            continue;
        }
        if (registry.entries.size() <= detail::kMaxEntries) {
            break;
        }
        registry.entries.erase(it);
        registry.order.pop_front();
    }
    const uint64_t generation = registry.nextGeneration++;
    registry.entries.insert_or_assign(dataPtr,
                                      detail::Entry(std::move(weakStorage), dataPtr, nbytes, quantMode, generation));
    registry.order.emplace_back(dataPtr, generation);
}

// Reject scheduler_metadata built for another quantization mode. Outside
// capture the serialized quantMode field on device is authoritative; under
// capture the host registry above is the fail-closed authority.
inline void Validate(const at::Tensor& metadata, int32_t expectedQuantMode, bool capturing, int64_t modeOffset)
{
    if (!capturing) {
        const auto recorded = metadata.narrow(0, modeOffset, static_cast<int64_t>(sizeof(uint32_t)))
                                  .to(at::Device(at::kCPU))
                                  .view(at::kInt);
        const int32_t recordedMode = recorded.item<int32_t>();
        TORCH_CHECK(recordedMode == expectedQuantMode, "scheduler_metadata was built for quantMode=", recordedMode,
                    " but this forward runs quantMode=", expectedQuantMode,
                    ": the two schedules are not interchangeable (design doc 10.5 decision 6)");
        return;
    }

    const auto storage = metadata.storage();
    const auto* currentStorage = storage.unsafeGetStorageImpl();
    const void* dataPtr = metadata.data_ptr();
    const int64_t nbytes = metadata.nbytes();
    bool registered = false;
    int32_t recordedMode = 0;
    {
        auto& registry = detail::GetRegistry();
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto it = registry.entries.find(dataPtr);
        if (it != registry.entries.end()) {
            const auto locked = it->second.storage.lock();
            const bool sameStorage = locked && locked.get() == currentStorage;
            if (!sameStorage) {
                // The recorded storage was freed (or this is a clone / a new
                // allocation reusing the address): forget the stale entry.
                registry.entries.erase(it);
            } else if (it->second.dataPtr == dataPtr && it->second.nbytes == nbytes) {
                registered = true;
                recordedMode = it->second.quantMode;
            }
        }
    }
    TORCH_CHECK(registered, "scheduler_metadata was not produced by get_scheduler_metadata, so its recorded "
                            "quantMode cannot be verified while the current stream is capturing "
                            "(design doc 10.5 decision 6)");
    TORCH_CHECK(recordedMode == expectedQuantMode, "scheduler_metadata was built for quantMode=", recordedMode,
                " but this forward runs quantMode=", expectedQuantMode,
                ": the two schedules are not interchangeable (design doc 10.5 decision 6)");
}

} // namespace fa_metadata_provenance

#endif
