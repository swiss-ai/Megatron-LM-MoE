"""Read uncompressed rank dumps and reconstruct their writer row indices."""

import struct
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=32)
def map_array(path, key):
    """Map an uncompressed NPZ member without reading the whole rank file."""
    with zipfile.ZipFile(path) as archive, open(path, "rb") as stream:
        member = archive.getinfo(f"{key}.npy")
        if member.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"Expected an uncompressed NPZ array in {path}")
        stream.seek(member.header_offset + 26)
        name_len, extra_len = struct.unpack("<HH", stream.read(4))
        stream.seek(name_len + extra_len, 1)
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NPY version {version} in {path}")
        if dtype.hasobject:
            raise ValueError(f"Unexpected object array in {path}")
        return np.memmap(path, mode="r", offset=stream.tell(), dtype=dtype, shape=shape,
                         order="F" if fortran else "C")


def writer_rows(sample, length, microbatch):
    start = (sample // microbatch) * (length * microbatch) + sample % microbatch
    return start + np.arange(length, dtype=np.int64) * microbatch


def dump_identity(path):
    info = Path(path).stat()
    return info.st_size, info.st_mtime_ns
