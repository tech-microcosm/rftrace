import numpy as np
import pytest

from rftrace.util.checksum import array_sha256, arrays_sha256


def test_value_dtype_and_shape_sensitivity():
    a = np.arange(6, dtype=np.float64)
    base = array_sha256(a)
    assert array_sha256(a.copy()) == base
    assert array_sha256(a.astype(np.float32)) != base
    assert array_sha256(a.reshape(2, 3)) != base
    b = a.copy()
    b[3] = np.nextafter(b[3], np.inf)
    assert array_sha256(b) != base


def test_layout_and_byte_order_invariance():
    a = np.arange(12, dtype=np.float64).reshape(3, 4)
    assert array_sha256(np.asfortranarray(a)) == array_sha256(a)
    assert array_sha256(a.astype(">f8")) == array_sha256(a)
    assert array_sha256(a.T.copy().T) == array_sha256(a)


def test_set_digest_is_order_independent_and_name_sensitive():
    x, y = np.zeros(3), np.ones(3)
    assert arrays_sha256({"x": x, "y": y}) == arrays_sha256({"y": y, "x": x})
    assert arrays_sha256({"x": x, "y": y}) != arrays_sha256({"x": y, "y": x})


def test_rejects_object_arrays():
    with pytest.raises(TypeError):
        array_sha256(np.array([object()]))
