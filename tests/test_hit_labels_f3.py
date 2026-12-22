"""check_pixel_labels on a format 4 plane, which has no on_sensor."""
import numpy as np
import pytest

from pysupera.hit_labels import check_pixel_labels


def _plane(frag, source="Pixel", on=None):
    d = {"volume": 0, "plane": 0, "source": source,
         "fragment_id": np.asarray(frag, dtype=np.int32)}
    if on is not None:
        d["on_sensor"] = np.asarray(on, dtype=bool)
    return d


def test_format3_pixel_needs_every_hit_traced():
    check_pixel_labels([_plane([0, 3, 3])])
    with pytest.raises(RuntimeError, match="0 hits off the sensor image carry "
                                           "a label and 1 on it carry none"):
        check_pixel_labels([_plane([0, -1, 3])])


def test_wire_planes_are_not_checked():
    check_pixel_labels([_plane([-1, 2], source="U")])


def test_before_format3_on_sensor_decides():
    check_pixel_labels([_plane([0, -1], on=[True, False])])
    with pytest.raises(RuntimeError):
        check_pixel_labels([_plane([0, 1], on=[True, False])])
