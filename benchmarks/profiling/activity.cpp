// Optional Windows x64 tracer. Only used by short diagnostic runs.
// Consume the toolkit's ABI directly (CUPTI 12.9), never copy its headers here.
#include <atomic>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#if defined(__MINGW32__)
#define __pragma(x) _Pragma(#x)
#undef __cdecl
#endif
#include <cupti_activity.h>
#include <cstddef>
static_assert(offsetof(CUpti_ActivityKernel9, start) == 16);

namespace {
CUpti_SubscriberHandle subscriber;
std::FILE *out, *copies;

std::FILE* create(const wchar_t* path) {
    int fd = _wopen(path, _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
    return fd < 0 ? nullptr : _fdopen(fd, "wb");
}
std::atomic<unsigned long long> dropped{0}, invalid{0};
std::mutex mutex;
constexpr size_t capacity = 8 << 20;

void CUPTIAPI receive(uint8_t** buffer, size_t* size, size_t* limit) {
    *size = capacity;
    *limit = 0;
    *buffer = static_cast<uint8_t*>(std::malloc(capacity));
    if (!*buffer) std::abort();
}

void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t* buffer,
                       size_t, size_t valid) {
    std::lock_guard<std::mutex> lock(mutex);
    CUpti_Activity *record = nullptr;
    while (valid) {
        const auto result = cuptiActivityGetNextRecord(buffer, valid, &record);
        if (result == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        if (result != CUPTI_SUCCESS) { ++invalid; break; }
        if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            const auto& m = *reinterpret_cast<CUpti_ActivityMemcpy6*>(record);
            if (std::fprintf(copies, "%llu,%llu,%u,%llu,%u\n", m.start, m.end,
                             m.copyKind, m.bytes, m.streamId) < 0) ++invalid;
            continue;
        }
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const auto& k = *reinterpret_cast<CUpti_ActivityKernel9*>(record);
        if (!k.start || k.start >= k.end || !k.name) { ++invalid; continue; }
        if (std::fprintf(out, "%llu,%llu,%s,%u,%llu,%u,%d,%d,%d,%u,%u\n",
                         k.start, k.end, k.name, k.graphId, k.graphNodeId,
                         k.streamId, k.gridX, k.gridY, k.blockX,
                         k.registersPerThread, k.localMemoryPerThread) < 0) ++invalid;
    }
    size_t n = 0;
    if (cuptiActivityGetNumDroppedRecords(ctx, stream, &n) != CUPTI_SUCCESS) ++invalid;
    dropped += n;
    std::free(buffer);
}

void CUPTIAPI subscriber_callback(void*, CUpti_CallbackDomain, CUpti_CallbackId,
                                  const void*) {}
} // namespace

#define TRY(x) do { const auto r = (x); if (r != CUPTI_SUCCESS) return int(r); } while (0)
extern "C" __declspec(dllexport) int begin_trace(const wchar_t* filename, const wchar_t* transfers) {
    TRY(cuptiSubscribe(&subscriber, subscriber_callback, nullptr));
    out = create(filename);
    copies = create(transfers);
    if (!out || !copies) return -1;
    std::fputs("start_ns,end_ns,kind,bytes,stream\n", copies);
    std::fputs("start_ns,end_ns,kernel,graph,node,stream,x,y,threads,regs,local_bytes\n", out);
    TRY(cuptiActivityRegisterCallbacks(receive, complete));
    TRY(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    TRY(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
    return 0;
}

extern "C" __declspec(dllexport) int end_trace() {
    TRY(cuptiActivityFlushAll(0));
    TRY(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    TRY(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
    TRY(cuptiUnsubscribe(subscriber));
    if (std::fclose(copies) != 0) return -2;
    if (std::fclose(out) != 0) return -2;
    if (invalid) return -3;
    if (dropped) return -4;
    return 0;
}
