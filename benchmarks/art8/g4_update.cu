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
#ifdef G5_CONV
    float power = regret_power(t);
#else
    float power = __fmul_rn(__fsqrt_rn(t), t);
#endif
    float pos = __fdiv_rn(power, __fadd_rn(power, 1.0f));
    float neg = 0.5f;
    float ratio = adjust_average(t, __fdiv_rn(__fsub_rn(t, 1.0f), t));
    float square = __fmul_rn(ratio, ratio);
    float discount = __fmul_rn(square, square);

    unsigned base = layout.x + live, pitch = layout.y & 65535u;
    float old[N], old_avg[N], child[N], policy[N], sum = 0.0f;
    float reach = own[parent];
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
    default: asm("trap;");
    }
}
