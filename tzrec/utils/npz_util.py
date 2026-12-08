# Copyright (c) 2025, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#    http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Streaming npz writer for seek-broken distributed filesystems.

``np.savez`` writes a zip and then seeks back to patch each entry's local file
header with its crc32/sizes. On an OSS-mounted filesystem that seek breaks, so
export today stages a local temp file and moves it into place -- which can
overflow local disk for large dynamic embedding shards.

This module writes an npz directly to the target path with no seek on the
output file and no local temp file, by forcing CPython ``zipfile`` into
streaming mode: each entry carries a bit-3 data descriptor (crc/sizes after the
payload) and the central directory is appended at the end. The output is
readable by ``np.load`` and by libzip (the TorchRecProcessor npz reader), which
locate entries through the central directory and ignore the local header
crc/sizes.
"""

import contextlib
import errno
import os
import uuid
import zipfile
from dataclasses import dataclass
from typing import Any, BinaryIO, Iterable, Iterator, Mapping, Tuple, Union

import numpy as np

_DEFAULT_WRITE_BUFFER_BYTES = 8 * 1024 * 1024


@dataclass
class StreamingArray:
    """An array provided as row chunks with a known final shape.

    Attributes:
        dtype: Numeric NumPy dtype of the complete array and every chunk.
        shape: Complete array shape, including the total number of rows.
        chunks: Iterable yielding arrays with matching dtype and trailing shape.
            Chunks are consumed once and written in C order.
    """

    dtype: np.dtype
    shape: Tuple[int, ...]
    chunks: Iterable[np.ndarray]


def _write_array_stream(fp: BinaryIO, array: StreamingArray) -> None:
    """Write one NPY header followed by a validated stream of numeric rows.

    Args:
        fp: Writable binary stream for the NPY entry.
        array: Array description and lazily produced row chunks.
    """
    dtype = np.dtype(array.dtype)
    if dtype.kind not in "buifc":
        raise ValueError(f"Streaming arrays require a numeric dtype, got {dtype}")
    if not array.shape or any(dim < 0 for dim in array.shape):
        raise ValueError(
            f"Streaming arrays require a nonnegative row shape: {array.shape}"
        )
    np.lib.format.write_array_header_1_0(
        fp,
        {
            "descr": np.lib.format.dtype_to_descr(dtype),
            "fortran_order": False,
            "shape": array.shape,
        },
    )
    rows = 0
    for chunk in array.chunks:
        if chunk.dtype != dtype:
            raise ValueError(f"Chunk dtype {chunk.dtype} does not match {dtype}")
        if chunk.ndim != len(array.shape) or chunk.shape[1:] != array.shape[1:]:
            raise ValueError(
                f"Chunk shape {chunk.shape} does not match array shape {array.shape}"
            )
        rows += chunk.shape[0]
        if rows > array.shape[0]:
            raise ValueError(f"Too many rows: expected {array.shape[0]}, got {rows}")
        if chunk.nbytes:
            fp.write(memoryview(np.ascontiguousarray(chunk)).cast("B"))
    if rows != array.shape[0]:
        raise ValueError(f"Too few rows: expected {array.shape[0]}, got {rows}")


class _Unseekable:
    """Writable binary stream wrapper that forces zipfile into streaming mode.

    CPython ``ZipFile`` probes seekability on open in ``"w"`` mode by calling
    ``tell()`` then ``seek()``; raising ``ESPIPE`` from ``seek`` flips it into
    unseekable mode, after which it emits bit-3 data descriptors instead of
    seeking back to rewrite local headers.

    Attributes:
        _fp: The underlying writable binary file object.
        _n: Running count of bytes written, returned from ``tell`` so the
            counter stays correct whether or not zipfile wraps this object in
            its own ``_Tellable`` adapter.
    """

    def __init__(self, fp: Any) -> None:
        self._fp = fp
        self._n = 0

    def write(self, data: bytes) -> int:
        """Write *data* through to the underlying stream and count bytes."""
        n = self._fp.write(data)
        self._n += len(data) if n is None else n
        return n

    def flush(self) -> None:
        """Flush the underlying stream."""
        self._fp.flush()

    def seekable(self) -> bool:
        """Report the stream as unseekable so zipfile uses data descriptors."""
        return False

    def seek(self, *args: Any, **kwargs: Any) -> int:
        """Reject seeks; zipfile catches this and switches to streaming mode."""
        raise OSError(errno.ESPIPE, "unseekable output stream")

    def tell(self) -> int:
        """Return the running write offset without touching the stream."""
        return self._n

    def close(self) -> None:
        """Close the underlying stream."""
        self._fp.close()


def savez_streaming(
    path: str,
    arrays: Union[Mapping[str, Any], Iterable[Tuple[str, Any]]],
    *,
    atomic: bool = True,
    buffer_size: int = _DEFAULT_WRITE_BUFFER_BYTES,
) -> None:
    """Write *arrays* (name -> array-like) to *path* as an npz, fully streaming.

    Entry naming and payload match ``np.savez``: each value is written as entry
    ``"<name>.npy"``, ``ZIP_STORED``, with NumPy's standard ``.npy``
    serialization, so the output is interchangeable with ``np.savez`` for
    readers that go through the central directory (``np.load``, libzip).
    Unlike ``np.savez`` it never seeks the output file and uses no local temp
    file, making it safe on OSS-mounted filesystems and immune to local-disk
    overflow on large shards.

    When *atomic* is True, a unique ``<path>.part.<uuid>`` sibling is streamed
    first and renamed into place only after completion so readers never see
    in-flight ``.npz`` files. Pass ``atomic=False`` inside newly created
    directories gated by a separate readiness marker (e.g., ``READY``) to
    write directly to *path* and avoid slow copy-and-delete renames on
    non-HNS OSS mounts.

    Args:
        path: Destination ``.npz`` path on the (possibly seek-broken) DFS mount.
        arrays: Mapping or iterable of ``(name, value)`` pairs where each value
            is an array-like (numpy or torch tensor) or a ``StreamingArray``
            for bounded-memory row writes; names must not carry a ``.npy``
            suffix, it is appended.
        atomic: If True (default), stage via ``<path>.part.<uuid>`` and
            ``os.replace``; if False, open and write *path* directly.
        buffer_size: Output file write buffer size in bytes (defaults to 8 MiB
            to coalesce writes across FUSE / OSS mounts).
    """
    if buffer_size <= 0:
        raise ValueError("buffer_size must be > 0")
    items = arrays.items() if isinstance(arrays, Mapping) else arrays
    target = f"{path}.part.{uuid.uuid4().hex}" if atomic else path
    # "xb" creates the target file exclusively, never over an existing path
    # or symlink, so it is always owned by this writer; only after it exists
    # may failure cleanup unlink it.
    raw = open(target, "xb", buffering=buffer_size)
    try:
        with raw:
            fp = _Unseekable(raw)
            with zipfile.ZipFile(fp, "w", allowZip64=True) as zf:
                for name, arr in items:
                    # force_zip64 keeps entries > ZIP64_LIMIT from raising and
                    # matches np.savez, which forces zip64 on every entry.
                    with zf.open(f"{name}.npy", "w", force_zip64=True) as ent:
                        if isinstance(arr, StreamingArray):
                            _write_array_stream(ent, arr)
                        else:
                            np.save(ent, arr)
        if atomic:
            os.replace(target, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(target)
        raise


def iter_npz_entry(
    zf: zipfile.ZipFile, name: str, batch_rows: int
) -> Iterator[np.ndarray]:
    """Stream the rows of an npz entry in batches without loading it whole.

    Args:
        zf: the opened ``.npz`` file.
        name: entry name without the ``.npy`` suffix.
        batch_rows: maximum number of rows per yielded batch.

    Yields:
        Consecutive row batches of the entry, shaped ``(n, *shape[1:])``.
    """
    with zf.open(f"{name}.npy") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(f)
        if fortran_order:
            raise ValueError(f"{zf.filename}:{name} is fortran ordered.")
        row_shape = tuple(shape[1:])
        row_bytes = int(np.prod(row_shape, dtype=np.int64)) * dtype.itemsize
        for start in range(0, shape[0], batch_rows):
            n = min(batch_rows, shape[0] - start)
            # a bytearray keeps the batch writable, e.g. for torch.from_numpy.
            buf = bytearray(f.read(n * row_bytes))
            yield np.frombuffer(buf, dtype=dtype).reshape((n,) + row_shape)
