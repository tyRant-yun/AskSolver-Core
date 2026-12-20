// Sparse overrides for the alternating resident worker. One launch per decision.
// A negative fixed entry marks a free action. The ordinary traversal normalizes
// its input, so constrained cells can store the current feasible policy in place
// of regrets. Only the affected free regrets need a separate bank.
using U = unsigned;

__device__ double clip(double x) { return fmin(1., fmax(x, 0.)); }

__device__ double block_sum(double x) {
    __shared__ double scratch[64];
    U t = threadIdx.x;
    scratch[t] = x;
    __syncthreads();
    for (U stride = 32; stride; stride >>= 1) {
        if (t < stride) scratch[t] += scratch[t + stride];
        __syncthreads();
    }
    double total = scratch[0];
    __syncthreads();
    return total;
}

// The aggregate decision factors into a coupled vector of target probabilities
// and one independent simplex per hand conditional on not choosing the target.
// Gradient ascent on the vector uses an adaptive step and projection onto
// [0,1]^n intersected with the fixed-reference weighted equality.
__device__ void project(double *extra, U n, float *fixed, U k, int j, double target) {
    double *mass = extra + n, *x = mass + n, *g = x + n;
    double norm = 0.;
    for (U i = threadIdx.x; i < n; i += 64) norm += g[i]*g[i];
    double energy = extra[4*n] + block_sum(norm);
    __syncthreads();
    if (!threadIdx.x) extra[4*n] = energy;
    double rate = energy > 0. ? sqrt(n / energy) : 0.;
    for (U i = threadIdx.x; i < n; i += 64) x[i] += rate*g[i];

    // The shift can be clipped once its effect on all but <1e-12 mass
    // saturates. The projection residual is also checked after persistence.
    double low = -1.e18, high = 1.e18, shift = 0.;
    if (target > 0. && target < 1.) {
        for (int it = 0; it < 96; ++it) {
            shift = (low + high) * .5;
            double part = 0.;
            for (U i = threadIdx.x; i < n; i += 64)
                part += mass[i] * clip(x[i] + shift*mass[i]);
            double error = block_sum(part) - target;
            if (fabs(error) < 1.e-10) break;
            if (error > 0.) high = shift;
            else low = shift;
        }
    }
    for (U i = threadIdx.x; i < n; i += 64) {
        x[i] = (mass[i] && (target == 0. || target == 1.))
             ? target : clip(x[i] + shift*mass[i]);
        fixed[i*k + j] = float(x[i]);
    }
}

extern "C" __global__ void update(float *policy, float *avg, const float *val,
    const U *counter, const U *children, const U *hands, float *fixed,
    float *regret, double *extra, U n, U k, U pitch, int j, double target,
    U dcfr, U finish) {
    U start = blockIdx.x*64 + threadIdx.x, stride = gridDim.x*64;
    float t = float(*counter);
    if (t && !finish) {
        for (U i = start; i < n; i += stride) {
            const U hand = hands[2*i];
            float *r = regret + i*k;
            const float *f = fixed + i*k;
            float sum = 0.f, count = 0.f;
            for (U a = 0; a < k; ++a) if (f[a] < 0.f) {
                sum += fmaxf(0.f, r[a]);
                count += 1.f;
            }
            float mean = 0.f;
            for (U a = 0; a < k; ++a) if (f[a] < 0.f) {
                float q = sum > 0.f ? fmaxf(0.f, r[a])/sum : 1.f/count;
                mean += q * val[children[a] + hand];
            }
            if (j >= 0)
                extra[3*n + i] = extra[i] * (val[children[j] + hand] - mean);
            for (U a = 0; a < k; ++a) if (f[a] < 0.f) {
                float v = r[a] + (val[children[a] + hand] - mean);
                float power = t*sqrtf(t);
                r[a] = dcfr ? v * (v >= 0.f ? power/(power+1.f) : .5f) : fmaxf(0.f, v);
            }
        }
        if (j >= 0) project(extra, n, fixed, k, j, target);
    }

    // The base kernel has already accumulated the feasible policy using its
    // actual own reach. At export reinsert fixed probabilities exactly and
    // retain a feasible policy even where own reach was always zero.
    for (U i = start; i < n; i += stride) {
        U live = hands[2*i+1];
        float *r = regret + i*k, *f = fixed + i*k;
        float sum = 0.f, count = 0.f;
        double residual = 1.;
        for (U a = 0; a < k; ++a) {
            if (f[a] >= 0.f) residual -= f[a];
            else {
                sum += finish ? avg[live + a*pitch] : fmaxf(0.f, r[a]);
                count += 1.f;
            }
        }
        if (finish && j >= 0 && (sum > 0.f || avg[live + j*pitch] > 0.f)) continue;
        for (U a = 0; a < k; ++a) {
            U p = live + a*pitch;
            float prob = f[a];
            if (prob < 0.f) {
                float weight = finish ? avg[p] : fmaxf(0.f, r[a]);
                prob = float(clip(residual)) * (sum > 0.f ? weight/sum : 1.f/count);
            }
            if (finish) avg[p] = prob;
            else policy[p] = prob;
        }
    }
}

// Called after the ordinary maximizing layer and before any parent reads it.
// Each value already sums compatible opponent hands and chance factors.
extern "C" __global__ void restricted(float *val, const U *children,
    const U *hands, const float *fixed, double *extra, U n, U k, U base,
    int j, double target) {
    U i = blockIdx.x*64 + threadIdx.x;
    if (i >= n) return;
    U hand = hands[2*i];
    double remaining = 1., result = 0.;
    float best = -3.4028234e38f;
    for (U a = 0; a < k; ++a) {
        float value = val[children[a] + hand];
        float p = fixed[i*k + a];
        if (p < 0.f) best = fmaxf(best, value);
        else {
            remaining -= p;
            result += double(p)*value;
        }
    }
    if (j < 0) {
        if (best > -3.4028234e38f) result += clip(remaining)*best;
    } else {
        // Fractional knapsack with deterministic tie-breaking by row index.
        const double *mass = extra+n;
        double delta = double(val[children[j] + hand]) - best;
        double take = delta > 0. ? 1. : 0.;
        if (mass[i] > 0.) {
            double before = 0., ratio = delta * extra[i] / mass[i];
            for (U h = 0; h < n; ++h) if (mass[h] > 0.) {
                U other = hands[2*h];
                float alt = -3.4028234e38f;
                for (U a = 0; a < k; ++a) if (a != j)
                    alt = fmaxf(alt, val[children[a]+other]);
                double gain = (double(val[children[j]+other]) - alt)*extra[h]/mass[h];
                if (gain > ratio || (gain == ratio && h < i)) before += mass[h];
            }
            take = clip((target-before)/mass[i]);
        }
        result = best + delta*take;
    }
    val[base + hand] = float(result);
}
