"""Regression pins for canonical checksums (GB-1 A2 provenance).

These digests were recorded on 2026-12-06 with numpy==2.5.5 (Windows x86_64, CPython 3.12.10).
A mismatch means the canonical encoding, a generator algorithm, or NumPy's random streams
changed. Investigate and document the cause; update a pin only as a deliberate, recorded change
(previously published benchmark inputs become irreproducible).
"""

import numpy as np
import pytest

from rftrace.rays import incoherent, point_source
from rftrace.scene import GENERATORS
from rftrace.util.checksum import array_sha256

SCENE_PINS = {
    "boxes": "0c7468974ce6956b806a001de89089e569ecc956aadfff1f96e06e0c210a7515",
    "city": "9479a18364a4a54febad085ca3cde05f435593f10b6d5650e77582992991be7f",
    "soup": "e501451d7baf960c63340bdd74421aaafef72a67eb38748ce9298e2131af2997",
    "spheres": "673478cc3f9fb2548520c1407659337e855b15e58a538cdd2a9d04b7905622c7",
}


def test_canonical_encoding_pin():
    digest = array_sha256(np.array([[1.0, 2.0, 3.0]]))
    assert digest == "42db7cba9a93a430989b62498536526305566d04a72def773a30f2b4bff221c6"


@pytest.mark.parametrize("name", sorted(SCENE_PINS))
def test_generator_pins(name):
    assert GENERATORS[name](1000, 0).checksums()["scene"] == SCENE_PINS[name]


def test_ray_generator_pins():
    box = [[0, 0, 0], [1, 1, 1]]
    assert (
        incoherent(box, 1000, 0).checksums()["rays"]
        == "c3d38a216d0cf8ab714c1a0da19aa12e92f377ccdcaa510211834b1eac0eefa7"
    )
    assert (
        point_source([0, 0, 0], 1000).checksums()["rays"]
        == "9d5c0b91720344d64108cb39ee4f66fde637201b2d297ed14dbf362c1d86a54b"
    )
