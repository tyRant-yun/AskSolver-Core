// One parent per grid row. Only the two packed forward functions use this ABI.
struct Parent {
    unsigned parent, packed, children[4];
};
static_assert(sizeof(Parent) == 24, "parent stride");

template<bool average>
__device__ __forceinline__ float weight(unsigned code) {
    // G1 DCFR clips negative regret before summation. Its average pass
    // instead preserves the sign, even on a rounded zero.
    if (!average && code >= 32768) return 0.0f;
    float magnitude = __fsub_rn(__uint_as_float(0x30800000u + ((code & 32767) << 14)),
                                __uint_as_float(0x30800000u));
    return average && code >= 32768 ? -magnitude : magnitude;
}

template<unsigned N, bool average, bool prune>
__device__ __forceinline__ void distribute(
    float *reach, const Parent &row, const unsigned short *bank,
    unsigned width, const unsigned short *inverse, const uint2 *mapper, unsigned hand)
{
    unsigned slot = row.packed >> 8;
    float parent = reach[row.parent + hand];
    if (!slot) {
        #pragma unroll
        for (unsigned k = 0; k < N; ++k)
            if (!prune || row.children[k]) reach[row.children[k] + hand] = parent;
        return;
    }
    uint2 layout = mapper[slot - 1];
    unsigned live = inverse[(layout.y >> 16) * width + hand];
    if (live == 65535) {
        #pragma unroll
        for (unsigned k = 0; k < N; ++k)
            if (!prune || row.children[k]) reach[row.children[k] + hand] = 0.0f;
        return;
    }
    float w[N], sum = 0.0f;
    #pragma unroll
    for (unsigned k = 0; k < N; ++k) {
        w[k] = weight<average>(bank[layout.x + live + k * (layout.y & 65535)]);
        sum = __fadd_rn(sum, w[k]);
    }
    #pragma unroll
    for (unsigned k = 0; k < N; ++k) {
        if (prune && !row.children[k]) continue;
        float p = sum > 0.0f ? __fdiv_rn(w[k], sum) : __fdiv_rn(1.0f, float(N));
        reach[row.children[k] + hand] = __fmul_rn(parent, p);
    }
}

template<bool average, bool prune = false>
__device__ __forceinline__ void forward(
    float *reach, const Parent *rows, const unsigned short *bank, unsigned width,
    const unsigned short *inverse, const uint2 *mapper)
{
    unsigned hand = blockIdx.x * blockDim.x + threadIdx.x;
    if (hand >= width) return;
    const Parent &row = rows[blockIdx.y];
    switch (row.packed & 255) {
    case 2: return distribute<2, average, prune>(reach, row, bank, width, inverse, mapper, hand);
    case 3: return distribute<3, average, prune>(reach, row, bank, width, inverse, mapper, hand);
    case 4: return distribute<4, average, prune>(reach, row, bank, width, inverse, mapper, hand);
    default: asm("trap;");
    }
}

extern "C" __global__ void reach_train(
    float *reach, const Parent *rows, const unsigned short *bank, unsigned width,
    unsigned, const unsigned short *inverse, const uint2 *mapper, unsigned)
{
    forward<false>(reach, rows, bank, width, inverse, mapper);
}

extern "C" __global__ void reach_avg(
    float *reach, const Parent *rows, const unsigned short *bank, unsigned width,
    unsigned, const unsigned short *inverse, const uint2 *mapper, unsigned)
{
    forward<true>(reach, rows, bank, width, inverse, mapper);
}

// Own reach is consumed only by regret updates. Zero offsets denote dead stores.
extern "C" __global__ void pruned_own(
    float *reach, const Parent *rows, const unsigned short *bank, unsigned width,
    unsigned, const unsigned short *inverse, const uint2 *mapper, unsigned)
{
    forward<false, true>(reach, rows, bank, width, inverse, mapper);
}
