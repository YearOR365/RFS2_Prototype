"""Bounded streaming reference operations over lazy RFS2 tensor views.

The CPU implementation is a NumPy reference path. Optional accelerator
callbacks own dtype decoding and device execution; device vectors/results are
never implicitly converted to NumPy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping

from .format import DTYPE_SIZES


class StreamingOperationError(RuntimeError):
    """Raised when a streaming operation cannot safely process its input."""


@dataclass(frozen=True)
class RowBlock:
    """A contiguous, row-aligned section of a two-dimensional tensor."""

    start_row: int
    row_count: int
    columns: int
    dtype: str
    data: bytes

    @property
    def nbytes(self) -> int:
        return len(self.data)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _tensor_shape(view: Any) -> tuple[int, int, str, int, int]:
    raw_shape = getattr(view, "shape", None)
    if not isinstance(raw_shape, (tuple, list)) or len(raw_shape) != 2:
        raise StreamingOperationError("Streaming linear operations require a rank-2 tensor view")
    rows, columns = raw_shape
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (rows, columns)):
        raise StreamingOperationError("Tensor shape must contain non-negative integers")
    dtype = str(getattr(view, "dtype", "")).upper()
    itemsize = DTYPE_SIZES.get(dtype)
    if itemsize is None:
        raise StreamingOperationError(f"Unsupported RFS2 tensor dtype: {dtype!r}")
    expected_bytes = rows * columns * itemsize
    declared_bytes = getattr(view, "nbytes", expected_bytes)
    if (
        isinstance(declared_bytes, bool)
        or not isinstance(declared_bytes, int)
        or declared_bytes != expected_bytes
    ):
        raise StreamingOperationError(
            f"Tensor nbytes metadata differs from shape/dtype: {declared_bytes!r} != {expected_bytes}"
        )
    return rows, columns, dtype, itemsize, expected_bytes


def _iter_view_blocks(
    view: Any,
    *,
    max_block_bytes: int,
    context: Any = None,
) -> Iterator[bytes | bytearray | memoryview]:
    iterator_factory = getattr(view, "iter_blocks", None)
    if not callable(iterator_factory):
        raise StreamingOperationError("Tensor view must expose iter_blocks()")
    try:
        iterator = iter(iterator_factory(max_block_bytes=max_block_bytes))
    except TypeError:
        # Compatibility with application-owned lazy views that expose only
        # iter_blocks(). Built-in RFS2/RFSRF/blob views accept the bound.
        iterator = iter(iterator_factory())
    while True:
        if context is not None:
            context.check_deadline()
        try:
            block = next(iterator)
        except StopIteration:
            break
        if not isinstance(block, (bytes, bytearray, memoryview)):
            raise StreamingOperationError("Tensor view yielded a non-bytes block")
        yield block


def iter_row_blocks(
    view: Any,
    *,
    max_block_bytes: int = 4 * 1024 * 1024,
    context: Any = None,
) -> Iterator[RowBlock]:
    """Yield row-aligned byte blocks whose payload never exceeds max_block_bytes.

    A single matrix row must fit within max_block_bytes. For very wide rows,
    use stream_linear's trusted accelerator path or increase the block limit.
    """
    max_block_bytes = _positive_int(max_block_bytes, "max_block_bytes")
    if context is None:
        context = getattr(view, "context", None)
    rows, columns, dtype, itemsize, expected_bytes = _tensor_shape(view)
    row_bytes = columns * itemsize
    if row_bytes > max_block_bytes:
        raise StreamingOperationError(
            f"One matrix row requires {row_bytes} bytes, above max_block_bytes={max_block_bytes}"
        )
    if expected_bytes == 0:
        return

    rows_per_block = max(1, max_block_bytes // max(1, row_bytes))
    rows_per_block = min(rows_per_block, max(1, rows))
    target_bytes = rows_per_block * row_bytes
    pending = bytearray()
    total_bytes = 0
    start_row = 0
    # pending bytearray, yielded immutable row-block copy, and the current
    # provider block may coexist while a consumer processes the yielded block.
    buffer_reservation = target_bytes * 3
    if context is not None:
        context.reserve(buffer_reservation)
    try:
        for raw_block in _iter_view_blocks(
            view,
            max_block_bytes=max_block_bytes,
            context=context,
        ):
            raw_view = memoryview(raw_block)
            offset = 0
            total_bytes += len(raw_view)
            if total_bytes > expected_bytes:
                raise StreamingOperationError("Tensor view yielded more bytes than declared")
            while offset < len(raw_view):
                if context is not None:
                    context.check_deadline()
                take = min(target_bytes - len(pending), len(raw_view) - offset)
                pending.extend(raw_view[offset:offset + take])
                offset += take
                if len(pending) == target_bytes:
                    block_rows = len(pending) // row_bytes if row_bytes else rows_per_block
                    yield RowBlock(
                        start_row=start_row,
                        row_count=block_rows,
                        columns=columns,
                        dtype=dtype,
                        data=bytes(pending),
                    )
                    start_row += block_rows
                    pending.clear()

        if total_bytes != expected_bytes or pending:
            raise StreamingOperationError(
                f"Tensor stream ended at {total_bytes} bytes; expected {expected_bytes}"
            )
    finally:
        if context is not None:
            context.release(buffer_reservation)


_NP_DTYPES = {
    "BOOL": "?",
    "U8": "u1",
    "I8": "i1",
    "F16": "<f2",
    "BF16": "bfloat16",
    "U16": "<u2",
    "I16": "<i2",
    "F32": "<f4",
    "U32": "<u4",
    "I32": "<i4",
    "F64": "<f8",
    "U64": "<u8",
    "I64": "<i8",
}


def stream_linear(
    view: Any,
    vector: Any,
    *,
    max_block_bytes: int = 4 * 1024 * 1024,
    max_output_bytes: int = 256 * 1024 * 1024,
    output_sink: Callable[[int, Any], Any] | None = None,
    accelerator: Callable[..., Any] | None = None,
    context: Any = None,
    output_dtype: str = "float32",
) -> Any:
    """Stream W @ x over a lazy two-dimensional tensor view.

    CPU mode decodes bounded row blocks with NumPy and returns a float32
    vector. Supplying output_sink streams each result block instead of
    collecting the complete output. The accelerator callback receives the
    original view and vector unchanged and owns device-side decoding,
    execution and output handling.
    """
    max_block_bytes = _positive_int(max_block_bytes, "max_block_bytes")
    max_output_bytes = _positive_int(max_output_bytes, "max_output_bytes")
    rows, columns, dtype, _, _ = _tensor_shape(view)
    context = context if context is not None else getattr(view, "context", None)
    if output_sink is not None and not callable(output_sink):
        raise TypeError("output_sink must be callable")
    if accelerator is not None:
        if not callable(accelerator):
            raise TypeError("accelerator must be callable")
        vector_shape = getattr(vector, "shape", None)
        if vector_shape is not None and tuple(vector_shape) != (columns,):
            raise StreamingOperationError(
                f"Accelerator vector shape must be ({columns},), got {tuple(vector_shape)}"
            )
        if context is not None:
            context.check_deadline()
        # Do not coerce vector, view blocks, or accelerator output to NumPy.
        return accelerator(
            view=view,
            vector=vector,
            max_block_bytes=max_block_bytes,
            max_output_bytes=max_output_bytes,
            output_dtype=output_dtype,
            output_sink=output_sink,
            context=context,
        )

    if columns == 0:
        raise StreamingOperationError("Linear operation requires at least one matrix column")
    try:
        import numpy as np
    except ImportError as exc:
        raise StreamingOperationError("NumPy is required for the CPU streaming reference kernel") from exc

    try:
        storage_dtype = np.dtype(_NP_DTYPES[dtype])
        output_np_dtype = np.dtype(output_dtype)
    except (KeyError, TypeError, ValueError) as exc:
        raise StreamingOperationError(
            f"NumPy does not provide a usable dtype for {dtype!r} or {output_dtype!r}; "
            "register a trusted accelerator for BF16/quantized formats"
        ) from exc
    if output_np_dtype.kind not in {"f", "i", "u"} or output_np_dtype.itemsize not in {1, 2, 4, 8}:
        raise StreamingOperationError(
            "CPU streaming output dtype must be a 1/2/4/8-byte real numeric dtype"
        )
    output_bytes = rows * output_np_dtype.itemsize if output_sink is None else 0
    if output_sink is None and output_bytes > max_output_bytes:
        raise StreamingOperationError(
            f"Output requires {output_bytes} bytes, above max_output_bytes={max_output_bytes}; "
            "provide output_sink to stream results"
        )

    vector_materialized = not hasattr(vector, "nbytes")
    vector_materialization_reservation = columns * 8 if vector_materialized else 0
    vector_reserved_bytes = 0
    float_reserved_bytes = 0
    if context is not None and vector_materialized:
        # Reserve before np.asarray() materializes a list/other Python sequence.
        context.reserve_external_memory(vector_materialization_reservation)
        vector_reserved_bytes = vector_materialization_reservation
    try:
        vector_array = np.asarray(vector)
        if vector_array.ndim != 1 or int(vector_array.shape[0]) != columns:
            raise StreamingOperationError(
                f"Vector shape must be ({columns},), got {tuple(vector_array.shape)}"
            )
        if vector_array.dtype.kind not in {"f", "i", "u"} or vector_array.dtype.itemsize not in {1, 2, 4, 8}:
            raise StreamingOperationError(
                "CPU streaming vector must use a real numeric dtype"
            )
        if context is not None and vector_materialized and vector_array.nbytes > vector_reserved_bytes:
            extra = int(vector_array.nbytes) - vector_reserved_bytes
            context.reserve_external_memory(extra)
            vector_reserved_bytes += extra
        needs_float_copy = vector_array.dtype != np.dtype(np.float32)
        if context is not None and needs_float_copy:
            float_reserved_bytes = columns * np.dtype(np.float32).itemsize
            context.reserve_external_memory(float_reserved_bytes)
        vector_float = vector_array.astype(np.float32, copy=False)
    except Exception:
        if context is not None:
            if float_reserved_bytes:
                context.release_external_memory(float_reserved_bytes)
            if vector_reserved_bytes:
                context.release_external_memory(vector_reserved_bytes)
        raise

    output = None
    output_reserved = False
    output_bytes = rows * output_np_dtype.itemsize if output_sink is None else 0
    if output_sink is None:
        try:
            if context is not None:
                context.reserve(output_bytes)
                output_reserved = True
            output = np.empty((rows,), dtype=output_np_dtype)
        except Exception:
            if output_reserved and context is not None:
                context.release(output_bytes)
            if context is not None:
                if float_reserved_bytes:
                    context.release_external_memory(float_reserved_bytes)
                if vector_reserved_bytes:
                    context.release_external_memory(vector_reserved_bytes)
            raise

    completed_rows = 0
    success = False
    try:
        row_blocks = iter_row_blocks(
            view,
            max_block_bytes=max_block_bytes,
            context=context,
        )
        for row_block in row_blocks:
            if context is not None:
                context.check_deadline()
                scratch_bytes = (
                    row_block.row_count * columns * np.dtype(np.float32).itemsize
                    + row_block.row_count * output_np_dtype.itemsize
                )
                context.reserve(scratch_bytes)
            else:
                scratch_bytes = 0
            try:
                matrix = np.frombuffer(row_block.data, dtype=storage_dtype)
                matrix = matrix.reshape((row_block.row_count, columns))
                matrix_float = matrix.astype(np.float32, copy=False)
                result = (matrix_float @ vector_float).astype(output_np_dtype, copy=False)

                if output_sink is not None:
                    output_sink(row_block.start_row, result)
                else:
                    output[row_block.start_row:row_block.start_row + row_block.row_count] = result
                completed_rows += row_block.row_count
                if context is not None:
                    context.check_deadline()
            finally:
                if context is not None:
                    context.release(scratch_bytes)

        if completed_rows != rows:
            raise StreamingOperationError(
                f"Streaming kernel produced {completed_rows} rows; expected {rows}"
            )
        if output_sink is not None:
            success = True
            return {
                "rows": rows,
                "columns": 1,
                "dtype": str(output_np_dtype),
                "streamed": True,
            }
        if context is not None:
            context.check_deadline()
        success = True
        return output
    finally:
        if not success and context is not None:
            if output_reserved:
                context.release(output_bytes)
            if float_reserved_bytes:
                context.release_external_memory(float_reserved_bytes)
            if vector_reserved_bytes:
                context.release_external_memory(vector_reserved_bytes)



def make_streaming_linear_executor(
    *,
    accelerator: Callable[..., Any] | None = None,
    max_block_bytes: int = 4 * 1024 * 1024,
    max_output_bytes: int = 256 * 1024 * 1024,
) -> Callable[[Any], Any]:
    """Build a trusted Family Graph executor for a declared matrix/vector op.

    The graph node may specify matrix_data_node_id. Otherwise exactly one
    READS tensor must be supplied. The vector is read from task vector or
    payload.vector. An optional accelerator is kept in this trusted executor
    closure and is never loaded from graph metadata.
    """
    _positive_int(max_block_bytes, "max_block_bytes")
    _positive_int(max_output_bytes, "max_output_bytes")
    if accelerator is not None and not callable(accelerator):
        raise TypeError("accelerator must be callable")

    def executor(request: Any) -> Any:
        inputs = request.inputs
        if not isinstance(inputs, Mapping):
            raise StreamingOperationError("Streaming linear executor inputs must be a mapping")
        vector = inputs.get("vector")
        payload = inputs.get("payload")
        task = inputs.get("task")
        if isinstance(task, Mapping):
            nested_payload = task.get("payload")
            if isinstance(nested_payload, Mapping):
                payload = nested_payload
        if vector is None and isinstance(payload, Mapping):
            vector = payload.get("vector")
        if vector is None:
            raise StreamingOperationError("Streaming linear executor requires task vector input")
        node_config = dict(request.node.spec.get("config", {}))
        matrix_id = node_config.get(
            "matrix_data_node_id",
            request.node.spec.get("matrix_data_node_id"),
        )
        if matrix_id is None:
            if len(request.data) != 1:
                raise StreamingOperationError(
                    "Streaming linear executor requires matrix_data_node_id or exactly one READS tensor"
                )
            matrix_view = next(iter(request.data.values()))
        else:
            matrix_view = request.data.get(str(matrix_id))
            if matrix_view is None:
                raise StreamingOperationError(
                    f"Declared matrix data node is not present in request data: {matrix_id}"
                )
        resources = dict(request.node.spec.get("resources", {}))
        node_block_bytes = _positive_int(
            resources.get("stream_block_bytes", max_block_bytes),
            "stream_block_bytes",
        )
        node_output_bytes = _positive_int(
            resources.get("max_output_bytes", max_output_bytes),
            "max_output_bytes",
        )
        return stream_linear(
            matrix_view,
            vector,
            max_block_bytes=min(max_block_bytes, node_block_bytes),
            max_output_bytes=min(max_output_bytes, node_output_bytes),
            accelerator=accelerator,
            context=request.context,
        )

    return executor


__all__ = [
    "RowBlock",
    "StreamingOperationError",
    "iter_row_blocks",
    "make_streaming_linear_executor",
    "stream_linear",
]
