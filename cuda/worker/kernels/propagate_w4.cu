// Packed DCFR training forward, one grid-Y row per decision parent.
struct Edge {
    unsigned parent, child, action, regret_offset, packed;
};
static_assert(sizeof(Edge) == 20, "packed edge ABI");

__device__ __forceinline__ float positive_regret(float x) {
    float y;
    asm("max.f32 %0, %1, 0f00000000;" : "=f"(y) : "f"(x));
    return y;
}

template<unsigned fixed>
__device__ __forceinline__ void propagate_actions(
    float *reach, const Edge *edges, const float *regret,
    unsigned pitch, unsigned hand, unsigned arity, float parent)
{
    float sum = 0.0f;
    float actions[fixed ? fixed : 1];
    #pragma unroll
    for (unsigned a = 0; a < (fixed ? fixed : arity); ++a) {
        float action = positive_regret(regret[a * pitch]);
        if (fixed) actions[a] = action;
        sum = __fadd_rn(sum, action);
    }
    float uniform = sum > 0.0f ? 0.0f : __fdiv_rn(1.0f, float(arity));
    #pragma unroll
    for (unsigned a = 0; a < (fixed ? fixed : arity); ++a) {
        float probability = uniform;
        if (sum > 0.0f) {
            float action = fixed ? actions[a] : positive_regret(regret[a * pitch]);
            probability = __fdiv_rn(action, sum);
        }
        reach[edges[a].child + hand] = __fmul_rn(parent, probability);
    }
}

extern "C" __global__ void propagate_w4(
    float *reach, const Edge *edges, const float *regret, unsigned width,
    const unsigned short *inverse, const unsigned *mapper,
    const unsigned *parents)
{
    unsigned hand = blockIdx.x * 64 + threadIdx.x;
    if (hand >= width) return;
    edges += parents[blockIdx.y];
    unsigned arity = edges[0].packed & 255;
    float parent = reach[edges[0].parent + hand];
    if (edges[0].action == 0xffffffffu) {
        for (unsigned a = 0; a < arity; ++a) reach[edges[a].child + hand] = parent;
        return;
    }

    mapper += 2 * (edges[0].packed >> 8);
    unsigned layout = mapper[1];
    unsigned live = inverse[(layout >> 16) * width + hand];
    if (live == 65535) {
        for (unsigned a = 0; a < arity; ++a) reach[edges[a].child + hand] = 0.0f;
        return;
    }
    regret += mapper[0] + live;
    unsigned pitch = layout & 65535;
    switch (arity) {
    case 1: return propagate_actions<1>(reach, edges, regret, pitch, hand, arity, parent);
    case 2: return propagate_actions<2>(reach, edges, regret, pitch, hand, arity, parent);
    case 3: return propagate_actions<3>(reach, edges, regret, pitch, hand, arity, parent);
    case 4: return propagate_actions<4>(reach, edges, regret, pitch, hand, arity, parent);
    default: return propagate_actions<0>(reach, edges, regret, pitch, hand, arity, parent);
    }
}
