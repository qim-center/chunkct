"""Tests for the ZEISS .txrm source on a tiny fake file (CPU only).

olefile cannot write .txrm (OLE) files, so `FakeTxrm` holds the entries the reader uses, as bytes
under the same keys. Real data are checked against CIL's ZEISSDataReader outside the test suite.
"""

import io
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from cil.io import ZEISSDataReader

import chunkct.sources.zeiss as zeiss
from chunkct import ZeissProjectionSource

N, H, W = 205, 4, 6  # > 200 projections, so they span three ImageData groups of 100
SOURCE_TO_AXIS, AXIS_TO_DETECTOR, VOXEL_UM = 100.0, 50.0, 20.0


class FakeTxrm:
    """Stand-in for olefile.OleFileIO: entries as bytes."""

    def __init__(self, entries):
        self.entries = entries

    def exists(self, key):
        return key in self.entries

    def openstream(self, key):
        return io.BytesIO(self.entries[key])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def projection(index):
    """Raw projection `index`: every pixel holds index + 1, except a gradient to see shifts."""
    return (index + 1 + np.arange(H * W).reshape(H, W) * 1000).astype("<u2")


def reference():
    return np.linspace(1000, 2000, H * W, dtype="<f4").reshape(H, W)


def fake_entries(**overrides):
    f4 = lambda values: np.asarray(values, "<f4").tobytes()  # noqa: E731
    i4 = lambda value: np.asarray([value], "<i4").tobytes()  # noqa: E731
    rng = np.random.default_rng(0)
    entries = {
        "ImageInfo/AcquisitionMode": i4(0),
        "ImageInfo/XrayGeometry": i4(1),
        "ImageInfo/OriginalDataRefCorrected": i4(0),
        "ImageInfo/NoOfImages": i4(N),
        "ImageInfo/ImageHeight": i4(H),
        "ImageInfo/ImageWidth": i4(W),
        "ImageInfo/DataType": i4(5),
        "ImageInfo/PixelSize": f4([VOXEL_UM]),
        "ImageInfo/Angles": f4(np.linspace(-180, 180, N)),
        "ImageInfo/StoRADistance": f4(np.full(N, -SOURCE_TO_AXIS)),
        "ImageInfo/DtoRADistance": f4(np.full(N, AXIS_TO_DETECTOR)),
        "ReferenceData/DataType": i4(10),
        "ReferenceData/Image": reference().tobytes(),
        "Alignment/X-Shifts": f4(rng.uniform(-3, 3, N)),
        "Alignment/Y-Shifts": f4(rng.uniform(-2, 2, N)),
    }
    for i in range(N):
        entries[f"ImageData{i // 100 + 1}/Image{i + 1}"] = projection(i).tobytes()
    entries.update(overrides)
    return {k: v for k, v in entries.items() if v is not None}


@pytest.fixture
def source(monkeypatch):
    entries = fake_entries()
    monkeypatch.setattr(zeiss.olefile, "OleFileIO", lambda path: FakeTxrm(entries))
    return ZeissProjectionSource("scan.txrm")


def test_metadata():
    m = zeiss.read_txrm_metadata(FakeTxrm(fake_entries()))
    assert (m.n_images, m.height, m.width) == (N, H, W)
    np.testing.assert_allclose(m.angles_deg, np.linspace(-180, 180, N), atol=1e-4)
    np.testing.assert_array_equal(m.reference, reference())
    assert (m.source_to_axis_mm, m.axis_to_detector_mm) == (SOURCE_TO_AXIS, AXIS_TO_DETECTOR)
    # pixel at the detector = magnification x pixel at the rotation axis
    assert m.detector_pixel_size_mm == pytest.approx(1.5 * VOXEL_UM / 1000)


def test_missing_shifts_are_zero():
    m = zeiss.read_txrm_metadata(
        FakeTxrm(fake_entries(**{"Alignment/X-Shifts": None, "Alignment/Y-Shifts": None}))
    )
    assert not m.x_shifts.any() and not m.y_shifts.any()


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"ImageInfo/AcquisitionMode": np.int32(1).tobytes()}, ValueError),  # a .txm volume
        ({"ImageInfo/XrayGeometry": np.int32(0).tobytes()}, ValueError),  # parallel beam
        ({"ImageInfo/OriginalDataRefCorrected": np.int32(1).tobytes()}, NotImplementedError),
        ({"ReferenceData/Image": None}, ValueError),
        ({"ImageInfo/DataType": np.int32(7).tobytes()}, ValueError),
    ],
    ids=["txm", "parallel", "ref-corrected", "no-reference", "unknown-dtype"],
)
def test_rejects_unsupported_files(overrides, error):
    with pytest.raises(error):
        zeiss.read_txrm_metadata(FakeTxrm(fake_entries(**overrides)))


@pytest.mark.parametrize(("start", "end"), [(0, 3), (98, 103), (199, 205)])
def test_reads_projections_across_groups(source, start, end):
    chunk = source.read_chunk(start, end)
    assert chunk.dtype == np.uint16
    np.testing.assert_array_equal(chunk, [projection(i) for i in range(start, end)])


def test_geometry(source):
    ag, ig = source.get_geometries()
    assert ag.shape == (N, H, W)
    assert ag.config.angles.angle_unit == "degree"
    np.testing.assert_allclose(ag.config.system.source.position, [0, -SOURCE_TO_AXIS, 0])
    np.testing.assert_allclose(ag.config.system.detector.position, [0, AXIS_TO_DETECTOR, 0])
    np.testing.assert_allclose(ag.config.panel.pixel_size, [0.03, 0.03])
    assert ig.voxel_size_x == pytest.approx(VOXEL_UM / 1000)


def linear_shift(image, y, x):
    """Bilinear shift written out: value at (row - y, col - x), edge pixels repeated outside."""
    h, w = image.shape
    rows, cols = np.clip(np.arange(h) - y, 0, h - 1), np.clip(np.arange(w) - x, 0, w - 1)
    by_row = np.stack([np.interp(rows, np.arange(h), image[:, j]) for j in range(w)], axis=1)
    return np.stack([np.interp(cols, np.arange(w), by_row[i]) for i in range(h)])


def test_transmission_divides_by_reference_then_shifts(source):
    """The reference is in detector coordinates, so divide first, then shift (by sub-pixels)."""
    start, end = 98, 103
    raw = source.read_chunk(start, end)
    transmission = source.process_transmission_chunk(raw.astype(np.float32), start, end)
    assert transmission.dtype == np.float32
    m = source.metadata
    assert np.any(np.abs(m.x_shifts[start:end] % 1 - 0.5) < 0.4)  # fractional shifts are tested
    for k, i in enumerate(range(start, end)):
        expected = linear_shift(raw[k] / reference(), m.y_shifts[i], m.x_shifts[i])
        np.testing.assert_allclose(transmission[k], expected, rtol=1e-5)


def test_cil_shift_method_equals_cil(source, monkeypatch):
    """Runs the reference division and shift of CIL's ZEISSDataReader itself on the fake scan."""
    raw = source.read_chunk(0, N)
    m = source.metadata

    # CIL reads the file with dxchange; give it the fake projections and metadata instead.
    fake_dxchange = SimpleNamespace(read_txrm=lambda path, slice_range: (raw, None))
    monkeypatch.setitem(sys.modules, "dxchange", fake_dxchange)
    reader = ZEISSDataReader()
    reader.file_name, reader._roi = "scan.txrm", False
    reader._geometry = source.get_geometries()[0]
    reader._metadata = {
        "number_of_images": N,
        "reference": m.reference,
        "x-shifts": m.x_shifts,
        "y-shifts": m.y_shifts,
    }
    expected = reader.read().as_array()

    source.shift_method = "cil"
    transmission = source.process_transmission_chunk(raw.astype(np.float32), 0, N)
    np.testing.assert_array_equal(transmission, expected)


def test_unknown_shift_method():
    with pytest.raises(ValueError, match="shift_method"):
        ZeissProjectionSource("scan.txrm", shift_method="cubic")
