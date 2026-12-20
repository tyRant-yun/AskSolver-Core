// Optional device-wide CUPTI PM samples. One training interval per worker.
// Never change permissions or driver settings if counters are unavailable.
#include <cstdlib>
#include <string>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#if defined(__MINGW32__)
#define __pragma(x) _Pragma(#x)
#endif
#include <cupti_target.h>
#include <cupti_profiler_target.h>
#include <cupti_profiler_host.h>
#include <cupti_pmsampling.h>

namespace {
CUpti_PmSampling_Object* sampler;
CUpti_Profiler_Host_Object* host;
std::vector<uint8_t> available, config, image;
const char* metrics[] = {"dram__bytes_read.sum", "dram__bytes_write.sum"};
const size_t num_metrics = sizeof(metrics) / sizeof(*metrics);
int failed_line = 0;
constexpr size_t samples = 16384;
} // namespace

#define PARAM(t,x) CUpti_##t##_Params x{}; x.structSize = CUpti_##t##_Params_STRUCT_SIZE
#define TRY(expr) do { const auto r = (expr); if (r != CUPTI_SUCCESS) { \
    failed_line = __LINE__; return int(r); }} while (0)
#define API extern "C" __declspec(dllexport) int

API pm_error_line() { return failed_line; }

API pm_setup() {
    PARAM(Profiler_Initialize, init);
    TRY(cuptiProfilerInitialize(&init));
    PARAM(Device_GetChipName, chip);
    TRY(cuptiDeviceGetChipName(&chip));
    PARAM(PmSampling_GetCounterAvailability, counters);
    TRY(cuptiPmSamplingGetCounterAvailability(&counters));
    available.resize(counters.counterAvailabilityImageSize);
    counters.pCounterAvailabilityImage = available.data();
    TRY(cuptiPmSamplingGetCounterAvailability(&counters));

    PARAM(Profiler_Host_Initialize, h);
    h.pChipName = chip.pChipName;
    h.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
    h.pCounterAvailabilityImage = available.data();
    TRY(cuptiProfilerHostInitialize(&h));
    host = h.pHostObject;
    PARAM(Profiler_Host_ConfigAddMetrics, add);
    add.pHostObject = host;
    add.ppMetricNames = metrics;
    add.numMetrics = num_metrics;
    TRY(cuptiProfilerHostConfigAddMetrics(&add));
    PARAM(Profiler_Host_GetConfigImageSize, size);
    size.pHostObject = host;
    TRY(cuptiProfilerHostGetConfigImageSize(&size));
    config.resize(size.configImageSize);
    PARAM(Profiler_Host_GetConfigImage, get);
    get.pHostObject = host;
    get.configImageSize = config.size();
    get.pConfigImage = config.data();
    TRY(cuptiProfilerHostGetConfigImage(&get));
    PARAM(Profiler_Host_GetNumOfPasses, passes);
    passes.configImageSize = config.size();
    passes.pConfigImage = config.data();
    TRY(cuptiProfilerHostGetNumOfPasses(&passes));
    if (passes.numOfPasses != 1) return -1;

    PARAM(PmSampling_Enable, enable);
    TRY(cuptiPmSamplingEnable(&enable));
    sampler = enable.pPmSamplingObject;
    PARAM(PmSampling_SetConfig, set);
    set.pPmSamplingObject = sampler;
    set.configSize = config.size();
    set.pConfig = config.data();
    set.hardwareBufferSize = 8 << 20;
    set.samplingInterval = 2000000; // ns
    set.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    set.hwBufferAppendMode = CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST;
    TRY(cuptiPmSamplingSetConfig(&set));

    PARAM(PmSampling_GetCounterDataSize, data);
    data.pPmSamplingObject = sampler;
    data.pMetricNames = metrics;
    data.numMetrics = num_metrics;
    data.maxSamples = samples;
    TRY(cuptiPmSamplingGetCounterDataSize(&data));
    image.resize(data.counterDataSize);
    PARAM(PmSampling_CounterDataImage_Initialize, reset);
    reset.pPmSamplingObject = sampler;
    reset.counterDataSize = image.size();
    reset.pCounterData = image.data();
    TRY(cuptiPmSamplingCounterDataImageInitialize(&reset));
    return 0;
}

API pm_start() {
    PARAM(PmSampling_Start, start);
    start.pPmSamplingObject = sampler;
    TRY(cuptiPmSamplingStart(&start));
    return 0;
}

API pm_stop(const wchar_t* filename) {
    PARAM(PmSampling_Stop, stop);
    stop.pPmSamplingObject = sampler;
    TRY(cuptiPmSamplingStop(&stop));
    PARAM(PmSampling_DecodeData, decode);
    decode.pPmSamplingObject = sampler;
    decode.pCounterDataImage = image.data();
    decode.counterDataImageSize = image.size();
    TRY(cuptiPmSamplingDecodeData(&decode));
    if (decode.overflow || decode.decodeStopReason != CUPTI_PM_SAMPLING_DECODE_STOP_REASON_END_OF_RECORDS)
        return -2;
    PARAM(PmSampling_GetCounterDataInfo, info);
    info.pCounterDataImage = image.data();
    info.counterDataImageSize = image.size();
    TRY(cuptiPmSamplingGetCounterDataInfo(&info));
    if (!info.numCompletedSamples || info.numCompletedSamples >= samples) return -3;
    int fd = _wopen(filename, _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
    if (fd < 0) return -4;
    auto* fp = _fdopen(fd, "wb");
    if (!fp) return -4;
    std::fputs("start_ns,end_ns,read_bytes,write_bytes\n", fp);
    for (size_t i=0; i<info.numCompletedSamples; ++i) {
        PARAM(PmSampling_CounterData_GetSampleInfo, span);
        span.pPmSamplingObject = sampler;
        span.pCounterDataImage = image.data();
        span.counterDataImageSize = image.size();
        span.sampleIndex = i;
        TRY(cuptiPmSamplingCounterDataGetSampleInfo(&span));
        double out[num_metrics]{};
        PARAM(Profiler_Host_EvaluateToGpuValues, eval);
        eval.pHostObject = host;
        eval.pCounterDataImage = image.data();
        eval.counterDataImageSize = image.size();
        eval.rangeIndex = i;
        eval.ppMetricNames = metrics;
        eval.numMetrics = num_metrics;
        eval.pMetricValues = out;
        TRY(cuptiProfilerHostEvaluateToGpuValues(&eval));
        if (std::fprintf(fp, "%llu,%llu,%.0f,%.0f\n", span.startTimestamp, span.endTimestamp,
                         out[0], out[1]) < 0) return -5;
    }
    return std::fclose(fp) == 0 ? 0 : -5;
}

API pm_close() {
    PARAM(PmSampling_Disable, disable);
    disable.pPmSamplingObject = sampler;
    TRY(cuptiPmSamplingDisable(&disable));
    PARAM(Profiler_Host_Deinitialize, done);
    done.pHostObject = host;
    TRY(cuptiProfilerHostDeinitialize(&done));
    PARAM(Profiler_DeInitialize, end);
    TRY(cuptiProfilerDeInitialize(&end));
    return 0;
}
