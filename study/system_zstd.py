"""One-shot Zstandard frames on hosts with stdlib zstd or system libzstd."""
from .store import _check

try:
    from compression import zstd
except ImportError:
    zstd = None


if zstd is None:
    from ctypes import CDLL, c_int, c_size_t, c_ulonglong, c_void_p, create_string_buffer
    from ctypes.util import find_library

    name = find_library("zstd")
    if not name:
        raise ImportError("physical Study requires zstandard, Python 3.14 zstd or libzstd")
    lib = CDLL(name)
    args = [c_void_p, c_size_t]
    for fn, types in ((lib.ZSTD_compressBound, [c_size_t]),
                      (lib.ZSTD_compress, args*2+[c_int]),
                      (lib.ZSTD_decompress, args*2),
                      (lib.ZSTD_findFrameCompressedSize, args)):
        fn.argtypes = types
        fn.restype = c_size_t
    lib.ZSTD_getFrameContentSize.argtypes = args
    lib.ZSTD_getFrameContentSize.restype = c_ulonglong


def compress(data, *, level=5):
    if zstd is not None:
        return zstd.compress(data, level=level)
    data = bytes(data)
    out = create_string_buffer(lib.ZSTD_compressBound(len(data)))
    n = lib.ZSTD_compress(out, len(out), data, len(data), level)
    _check(0 < n <= len(out), "zstd compression failed")
    return out.raw[:n]


def decompress(data, limit):
    if zstd is not None:
        try:
            size = zstd.get_frame_info(data).decompressed_size
            _check(size is not None and 0 <= size <= limit, "oversize frame")
            decoder = zstd.ZstdDecompressor()
            out = decoder.decompress(data, max_length=size+1)
            _check(decoder.eof and not decoder.unused_data and len(out) == size,
                   "invalid zstd frame")
            return out
        except zstd.ZstdError as exc:
            raise ValueError("invalid zstd frame") from exc
    data = bytes(data)
    size = lib.ZSTD_getFrameContentSize(data, len(data))
    _check(size <= limit and lib.ZSTD_findFrameCompressedSize(data, len(data)) == len(data),
           "invalid zstd frame")
    out = create_string_buffer(size)
    _check(lib.ZSTD_decompress(out, size, data, len(data)) == size, "invalid zstd data")
    return out.raw
