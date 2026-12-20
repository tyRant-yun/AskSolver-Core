"""Uncompressed control: identical G4 discounts and G5 reach, both banks FP32."""
from fixture import require
from g4_schedule import _DYNAMIC
from w3_discount import CUBIC, UPDATES, image as original


def image(path):
    # Start before state.image changes the addressing and rounding of packed.ptx.
    code = original(path)
    if path.stem not in UPDATES:
        return code
    require(code.count(CUBIC) == 1, "unexpected FP32 average update")
    return code.replace(CUBIC, _DYNAMIC, 1)


def forward(src):
    start = src.index("template<bool average>")
    end = src.index("template<unsigned N, bool average, bool prune>")
    old = "const unsigned short *bank"
    require(src.count(old) == 5 and start < end, "unexpected FP32 reach ABI")
    return src[:start] + """
template<bool average>
__device__ __forceinline__ float weight(float x) {
    return average ? x : fmaxf(x, 0.0f);
}

""" + src[end:].replace(old, "const float *bank")


def update(src):
    start = src.index("__device__ __forceinline__ float unpack_cell")
    end = src.index("template<unsigned N>")
    require(start < end, "unexpected FP32 update")
    for bank in ("reg", "avg"):
        old = "unsigned short *" + bank
        require(src.count(old) == 2, "unexpected FP32 bank")
        src = src.replace(old, "float *" + bank)
    return src[:start] + """
__device__ __forceinline__ float unpack_cell(float x) { return x; }
__device__ __forceinline__ float pack_cell(float x, unsigned) { return x; }

""" + src[end:]
