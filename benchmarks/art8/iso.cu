// One block row per flop frontier, one thread per physical hero hand.
// Reach and values have already been filtered for dead cards. The leaf
// payoffs already include 1/45 (and 1/44 for river leaves).
extern "C" __global__ void iso_collect(
    float *values, const unsigned *rows, const unsigned short *inverse,
    unsigned width, unsigned count, unsigned first) {
    unsigned h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= width) return;
    rows += blockIdx.y * 2;
    float *dst = values + rows[0] * width;
    const float *src = values + rows[1] * width;
    float total = first ? 0.0f : dst[h];
    for (unsigned i = 0; i < count; ++i)
        total += src[inverse[i * width + h]];
    dst[h] = total;
}

// Preserve exact suit equality of subsequent flop reaches even when distinct
// summation orders differ by an ulp. Canonical lanes are read-only.
extern "C" __global__ void iso_flop(
    float *regret, float *average, const unsigned *offsets,
    const unsigned short *canonical, unsigned width) {
    unsigned h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= width) return;
    unsigned source = canonical[h];
    if (source == h) return;
    unsigned start = offsets[blockIdx.y];
    regret[start + h] = regret[start + source];
    average[start + h] = average[start + source];
}
