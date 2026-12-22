#define BIAS 813694976u
#define REGRET_STEP 6787u
#define AVERAGE_STEP 10127u
#define ARITY_STEP 3571u
#define ACTION_STEP 6257u
// One parent per grid row. Only the two packed forward functions use this ABI.
struct Parent {
    unsigned parent, packed, children[11];
};
static_assert(sizeof(Parent) == 52, "parent stride");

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
    case 1: return distribute<1, average, prune>(reach, row, bank, width, inverse, mapper, hand);
    case 5: return distribute<5, average, prune>(reach, row, bank, width, inverse, mapper, hand);
    case 6: return distribute<6, average, prune>(reach, row, bank, width, inverse, mapper, hand);
    case 7: return distribute<7, average, prune>(reach, row, bank, width, inverse, mapper, hand);
    case 8: return distribute<8, average, prune>(reach, row, bank, width, inverse, mapper, hand);
    case 9: return distribute<9, average, prune>(reach, row, bank, width, inverse, mapper, hand);
    case 10: return distribute<10, average, prune>(reach, row, bank, width, inverse, mapper, hand);
    case 11: return distribute<11, average, prune>(reach, row, bank, width, inverse, mapper, hand);
    default: asm("trap;");
    }
}

extern "C" __global__ void reach_train(
    float *reach, const Parent *rows, const unsigned short *bank, unsigned width,
    unsigned, const unsigned short *inverse, const uint2 *mapper, unsigned)
{
    forward<false, true>(reach, rows, bank, width, inverse, mapper);
}

extern "C" __global__ void reach_avg(
    float *reach, const Parent *rows, const unsigned short *bank, unsigned width,
    unsigned, const unsigned short *inverse, const uint2 *mapper, unsigned)
{
    forward<true>(reach, rows, bank, width, inverse, mapper);
}


// Same two signed E6M9 banks and rounding phases as state.image.
__device__ __forceinline__ float unpack_cell(unsigned code) {
    float x = __fsub_rn(__uint_as_float(BIAS + ((code & 32767u) << 14)), __uint_as_float(BIAS));
    return code & 32768u ? -x : x;
}

__device__ __forceinline__ unsigned short pack_cell(float x, unsigned noise) {
    unsigned sign = (__float_as_uint(x) >> 16) & 32768u;
    unsigned mag = __float_as_uint(__fadd_rn(fabsf(x), __uint_as_float(BIAS)));
    unsigned code = mag + (noise & 16383u) - BIAS;
    if (code >= 0x20000000u) asm("trap;");
    return sign | (code >> 14);
}

template<unsigned N>
__device__ __forceinline__ void reduce_row(
    float *values, uint4 row, const uint2 *edges, unsigned short *reg,
    unsigned short *avg, const float *own, unsigned width, const unsigned short *inverse,
    const uint2 *mapper, const unsigned *counter, unsigned hand)
{
    const unsigned parent = row.x + hand;
    float ev = 0.0f;
    if (!row.w) {
        #pragma unroll
        for (unsigned k = 0; k < N; ++k)
            ev = __fadd_rn(ev, values[edges[row.y + k].x + hand]);
        values[parent] = ev;
        return;
    }

    uint2 layout = mapper[row.w - 1];
    unsigned live = inverse[(layout.y >> 16) * width + hand];
    if (live == 65535u) {
        values[parent] = 0.0f;
        return;
    }

    const unsigned ti = *counter;
    const float t = __uint2float_rn(ti);
    float power = __fmul_rn(__fsqrt_rn(t), t);
    float pos = __fdiv_rn(power, __fadd_rn(power, 1.0f));
    float neg = 0.5f;
    float ratio = __fdiv_rn(__fsub_rn(t, 1.0f), t);
    float discount = __fmul_rn(ratio, ratio);

    unsigned base = layout.x + live, pitch = layout.y & 65535u;
    float old[N], old_avg[N], child[N], policy[N], sum = 0.0f;
    float reach = own[edges[row.y].y + hand];
    #pragma unroll
    for (unsigned k = 0; k < N; ++k) {
        old[k] = unpack_cell(reg[base + k * pitch]);
        old_avg[k] = unpack_cell(avg[base + k * pitch]);
        child[k] = values[edges[row.y + k].x + hand];
        policy[k] = fmaxf(old[k], 0.0f);
        sum = __fadd_rn(sum, policy[k]);
    }
    #pragma unroll
    for (unsigned k = 0; k < N; ++k) {
        policy[k] = sum > 0.0f ? __fdiv_rn(policy[k], sum) : __fdiv_rn(1.0f, float(N));
        ev = __fmaf_rn(child[k], policy[k], ev);
    }
    values[parent] = ev;
    #pragma unroll
    for (unsigned k = 0; k < N; ++k) {
        float r = __fadd_rn(old[k], __fsub_rn(child[k], ev));
        float next = __fmul_rn(r, r >= 0.0f ? pos : neg);
        float mixed = __fmaf_rn(reach, policy[k], __fmul_rn(old_avg[k], discount));
        unsigned phase = N * ARITY_STEP + k * ACTION_STEP;
        reg[base + k * pitch] = pack_cell(next, ti * REGRET_STEP + phase);
        avg[base + k * pitch] = pack_cell(mixed, ti * AVERAGE_STEP + phase);
    }
}

extern "C" __global__ void reduce_update(
    float *values, const uint4 *rows, const uint2 *edges, unsigned short *reg,
    unsigned short *avg, const float *own, unsigned width, const unsigned short *inverse,
    const uint2 *mapper, const unsigned *counter)
{
    unsigned hand = blockIdx.x * blockDim.x + threadIdx.x;
    if (hand >= width) return;
    uint4 row = rows[blockIdx.y];
    switch (row.z) {
    case 2: return reduce_row<2>(values, row, edges, reg, avg, own, width, inverse, mapper, counter, hand);
    case 3: return reduce_row<3>(values, row, edges, reg, avg, own, width, inverse, mapper, counter, hand);
    case 4: return reduce_row<4>(values, row, edges, reg, avg, own, width, inverse, mapper, counter, hand);
    case 1: return reduce_row<1>(values, row, edges, reg, avg, own, width, inverse, mapper, counter, hand);
    case 5: return reduce_row<5>(values, row, edges, reg, avg, own, width, inverse, mapper, counter, hand);
    case 6: return reduce_row<6>(values, row, edges, reg, avg, own, width, inverse, mapper, counter, hand);
    case 7: return reduce_row<7>(values, row, edges, reg, avg, own, width, inverse, mapper, counter, hand);
    case 8: return reduce_row<8>(values, row, edges, reg, avg, own, width, inverse, mapper, counter, hand);
    case 9: return reduce_row<9>(values, row, edges, reg, avg, own, width, inverse, mapper, counter, hand);
    case 10: return reduce_row<10>(values, row, edges, reg, avg, own, width, inverse, mapper, counter, hand);
    case 11: return reduce_row<11>(values, row, edges, reg, avg, own, width, inverse, mapper, counter, hand);
    default: asm("trap;");
    }
}

extern "C" __global__ void collect_rivers(float *val, const unsigned *rows,
                                          unsigned width, const unsigned *lookup) {
    unsigned hand = blockIdx.x * blockDim.x + threadIdx.x;
    if (hand >= width) return;
    rows += 50 * blockIdx.y;
    float total = 0.0f;
    for (unsigned i=0; i<48; ++i) {
        unsigned code = lookup[i*width + hand];
        total = __fadd_rn(total, val[rows[1+(code >> 16)]*width + (code & 65535)]);
    }
    val[rows[0]*width + hand] = total;
}

extern "C" __global__ void sync_turn(unsigned short *reg, unsigned short *avg,
                                     const unsigned *offsets, const unsigned short *source,
                                     unsigned pitch) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pitch || source[i] == i) return;
    unsigned base = offsets[blockIdx.y];
    reg[base+i] = reg[base+source[i]];
    avg[base+i] = avg[base+source[i]];
}
