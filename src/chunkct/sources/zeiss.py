"""ZEISS Xradia scans: projections and geometry read directly from the .txrm file.

A .txrm is an OLE (Compound File) container holding the raw projections, the scan settings, one
reference (flat-field) image and per-projection detector shifts. It is read with olefile, using the
same entries as CIL's ZEISSDataReader (which reads them through dxchange).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import olefile
import scipy.ndimage
from cil.framework import AcquisitionGeometry

from chunkct.sources.base import ProjectionSource

# ImageInfo/DataType and ReferenceData/DataType codes
_DTYPES = {5: np.dtype("<u2"), 10: np.dtype("<f4")}


def _array(ole, key: str, dtype: str) -> np.ndarray:
    return np.frombuffer(ole.openstream(key).read(), dtype=dtype)


def _scalar(ole, key: str, dtype: str):
    return _array(ole, key, dtype)[0].item()


def _dtype(code: int, what: str) -> np.dtype:
    if code not in _DTYPES:
        raise ValueError(f"Unsupported {what} data type code {code} (known: {sorted(_DTYPES)}).")
    return _DTYPES[code]


@dataclass(frozen=True)
class TxrmMetadata:
    """What is needed from a .txrm to reconstruct it. Distances in mm, shifts in pixels."""

    n_images: int
    height: int
    width: int
    dtype: np.dtype
    angles_deg: np.ndarray
    x_shifts: np.ndarray
    y_shifts: np.ndarray
    voxel_size_um: float
    source_to_axis_mm: float
    axis_to_detector_mm: float
    reference: np.ndarray

    @property
    def detector_pixel_size_mm(self) -> float:
        # ImageInfo/PixelSize is the pixel size at the rotation axis (the voxel size); the detector
        # pixel is larger by the geometric magnification.
        magnification = (self.source_to_axis_mm + self.axis_to_detector_mm) / self.source_to_axis_mm
        return magnification * self.voxel_size_um / 1000


def read_txrm_metadata(ole) -> TxrmMetadata:
    """Read the scan settings, reference image and shifts from an open .txrm (olefile.OleFileIO)."""
    if _scalar(ole, "ImageInfo/AcquisitionMode", "<i4") != 0:
        raise ValueError("Not a projection file (.txrm): AcquisitionMode is not 0.")
    if _scalar(ole, "ImageInfo/XrayGeometry", "<i4") != 1:
        raise ValueError("Only cone-beam scans are supported (ImageInfo/XrayGeometry is not 1).")
    if ole.exists("ImageInfo/OriginalDataRefCorrected") and _scalar(
        ole, "ImageInfo/OriginalDataRefCorrected", "<i4"
    ):
        raise NotImplementedError(
            "The projections in this file are already reference-corrected "
            "(ImageInfo/OriginalDataRefCorrected); this is not supported."
        )
    if not ole.exists("ReferenceData/Image"):
        raise ValueError("No reference image (ReferenceData/Image) in the file.")

    n = _scalar(ole, "ImageInfo/NoOfImages", "<u4")
    height = _scalar(ole, "ImageInfo/ImageHeight", "<u4")
    width = _scalar(ole, "ImageInfo/ImageWidth", "<u4")

    reference_dtype = _dtype(_scalar(ole, "ReferenceData/DataType", "<u4"), "reference")
    reference = _array(ole, "ReferenceData/Image", reference_dtype).reshape(height, width)

    shifts = []
    for key in ("Alignment/X-Shifts", "Alignment/Y-Shifts"):
        shifts.append(_array(ole, key, f"<{n}f4")[0] if ole.exists(key) else np.zeros(n, "f4"))

    # Distances are stored per projection; like CIL, use the first one (they vary only slightly).
    return TxrmMetadata(
        n_images=n,
        height=height,
        width=width,
        dtype=_dtype(_scalar(ole, "ImageInfo/DataType", "<u4"), "image"),
        angles_deg=_array(ole, "ImageInfo/Angles", f"<{n}f4")[0].astype(np.float64),
        x_shifts=shifts[0],
        y_shifts=shifts[1],
        voxel_size_um=_scalar(ole, "ImageInfo/PixelSize", "<f4"),
        source_to_axis_mm=abs(_array(ole, "ImageInfo/StoRADistance", f"<{n}f4")[0][0].item()),
        axis_to_detector_mm=abs(_array(ole, "ImageInfo/DtoRADistance", f"<{n}f4")[0][0].item()),
        reference=reference.astype(np.float32),
    )


def read_txrm_projections(ole, metadata: TxrmMetadata, start: int, end: int) -> np.ndarray:
    """Read projections [start, end) from an open .txrm, as stored (no corrections)."""
    if not 0 <= start < end <= metadata.n_images:
        raise ValueError(f"Invalid range [{start}, {end}) for {metadata.n_images} projections.")
    out = np.empty((end - start, metadata.height, metadata.width), dtype=metadata.dtype)
    for i, index in enumerate(range(start, end)):
        # Projections are grouped by 100: ImageData1/Image1..Image100, ImageData2/Image101, ...
        key = f"ImageData{index // 100 + 1}/Image{index + 1}"
        out[i] = _array(ole, key, metadata.dtype).reshape(metadata.height, metadata.width)
    return out


class ZeissProjectionSource(ProjectionSource):
    """Projections and geometry from a ZEISS Xradia .txrm file.

    Raw counts are stored as read. At reconstruction time each projection is divided by the
    reference image and then shifted back by its recorded detector shift (``Alignment/X-Shifts``,
    ``Y-Shifts``), in that order: the reference is in detector coordinates.

    Parameters
    ----------
    txrm_path
        ZEISS .txrm file.
    shift_method
        How the detector shifts, which are fractions of a pixel, are applied. "linear" (default):
        by the exact shift, with linear interpolation; pixels shifted in from outside the detector
        repeat its edge. "cil": as CIL's ZEISSDataReader, by whole pixels (truncated) and wrapping
        around the edges; for comparing with CIL.
    """

    def __init__(self, txrm_path, shift_method: Literal["linear", "cil"] = "linear"):
        if shift_method not in ("linear", "cil"):
            raise ValueError(f"shift_method must be 'linear' or 'cil', got {shift_method!r}.")
        self.shift_method = shift_method
        self.txrm_path = Path(txrm_path)
        with olefile.OleFileIO(str(self.txrm_path)) as ole:
            self.metadata = read_txrm_metadata(ole)
        m = self.metadata
        if m.dtype != np.uint16:
            raise NotImplementedError(f"Only uint16 projections are supported, got {m.dtype}.")

        pixel = m.detector_pixel_size_mm
        self.ag = (
            AcquisitionGeometry.create_Cone3D(
                source_position=[0, -m.source_to_axis_mm, 0],
                detector_position=[0, m.axis_to_detector_mm, 0],
            )
            .set_panel([m.width, m.height], pixel_size=[pixel, pixel])
            .set_angles(m.angles_deg, angle_unit="degree")
        )
        self.ag.dimension_labels = ["angle", "vertical", "horizontal"]
        self.ig = self.ag.get_ImageGeometry()

    def get_geometries(self):
        return self.ag, self.ig

    def read_chunk(self, start, end):
        with olefile.OleFileIO(str(self.txrm_path)) as ole:
            return read_txrm_projections(ole, self.metadata, start, end)

    def process_transmission_chunk(self, chunk, start, end):
        chunk /= self.metadata.reference
        for k, index in enumerate(range(start, end)):
            shift = (self.metadata.y_shifts[index], self.metadata.x_shifts[index])
            if self.shift_method == "linear":
                chunk[k] = scipy.ndimage.shift(chunk[k], shift, order=1, mode="nearest")
            else:
                chunk[k] = np.roll(chunk[k], (int(shift[0]), int(shift[1])), axis=(0, 1))
        return chunk
