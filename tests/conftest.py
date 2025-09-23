"""Test configuration providing a minimal numpy stub for environments without it."""

from __future__ import annotations

import math
import sys
import types
from typing import Any, Iterable, Sequence, Tuple


if "numpy" not in sys.modules:
    fake_numpy = types.ModuleType("numpy")

    class FakeArray:
        """Lightweight array-like container supporting the subset we need for tests."""

        def __init__(self, data: Any, dtype: Any = float, shape: Tuple[int, ...] | None = None):
            self.dtype = dtype
            self._data = data
            self._shape = shape or self._infer_shape(data)

        @staticmethod
        def _infer_shape(data: Any) -> Tuple[int, ...]:
            if isinstance(data, list):
                if not data:
                    return (0,)
                if isinstance(data[0], list):
                    return (len(data), len(data[0]))
                return (len(data),)
            return (1,)

        def __iter__(self):
            return iter(self._data)

        def __getitem__(self, item):
            return self._data[item]

        @property
        def shape(self) -> Tuple[int, ...]:
            return self._shape

        @property
        def size(self) -> int:
            total = 1
            for dim in self._shape:
                total *= dim
            return total

        def mean(self) -> float:
            if not self._data:
                return 0.0
            return sum(self._data) / len(self._data)

        def __repr__(self) -> str:  # pragma: no cover - debugging helper
            return f"FakeArray({self._data!r}, dtype={self.dtype}, shape={self._shape})"

    def _normalise_data(data: Any) -> Tuple[Any, Tuple[int, ...]]:
        if isinstance(data, FakeArray):
            return data._data, data.shape
        if isinstance(data, list):
            if not data:
                return [], (0,)
            first = data[0]
            if isinstance(first, FakeArray):
                nested = [row._data for row in data]
                inner_shape = first.shape[0] if isinstance(first.shape, tuple) else 0
                return nested, (len(nested), inner_shape)
            if isinstance(first, list):
                return [list(row) for row in data], (len(data), len(first))
            return list(data), (len(data),)
        return [data], (1,)

    def _apply_dtype(data: Any, dtype: Any) -> Any:
        if isinstance(data, list):
            return [
                _apply_dtype(element, dtype) if isinstance(element, list) else dtype(element)
                for element in data
            ]
        return dtype(data)

    def array(data: Any, dtype: Any = float):
        normalized, shape = _normalise_data(data)
        converted = _apply_dtype(normalized, dtype)
        return FakeArray(converted, dtype=dtype, shape=shape)

    def asarray(data: Any, dtype: Any = float):
        return array(data, dtype=dtype)

    def zeros(shape: Sequence[int] | int, dtype: Any = float):
        if isinstance(shape, int):
            data = [dtype(0) for _ in range(shape)]
            inferred_shape = (shape,)
        else:
            dims = list(shape)
            if len(dims) == 1:
                data = [dtype(0) for _ in range(dims[0])]
            else:
                rows, cols = dims[0], dims[1]
                data = [[dtype(0) for _ in range(cols)] for _ in range(rows)]
            inferred_shape = tuple(dims)
        return FakeArray(data, dtype=dtype, shape=inferred_shape)

    class _FakeFinfo:
        def __init__(self, max_value: float):
            self.max = max_value

    def finfo(_dtype: Any) -> _FakeFinfo:
        return _FakeFinfo(1e9)

    fake_numpy.ndarray = FakeArray
    fake_numpy.array = array
    fake_numpy.asarray = asarray
    fake_numpy.zeros = zeros
    fake_numpy.float32 = float
    fake_numpy.finfo = finfo
    fake_numpy.sqrt = math.sqrt
    fake_numpy.bool_ = bool
    fake_numpy.number = (int, float)
    fake_numpy.object_ = object
    fake_numpy.isscalar = lambda obj: not isinstance(obj, (list, FakeArray))

    sys.modules["numpy"] = fake_numpy

if "pandas" not in sys.modules:
    fake_pandas = types.ModuleType("pandas")
    fake_pandas.DataFrame = object
    sys.modules["pandas"] = fake_pandas
