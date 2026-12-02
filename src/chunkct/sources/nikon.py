"""Nikon scans: geometry from the .xtekct file, projections from the TIFFs it points to."""

from pathlib import Path

import numpy as np
from cil.io import NikonDataReader

from chunkct.sources.tiff import TiffProjectionSource


def read_nikon_white_level(xtekct_path) -> float:
    """Return ``WhiteLevel`` from a Nikon .xtekct file: the detector value for no attenuation."""
    with open(xtekct_path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("WhiteLevel="):
                return float(line.split("=", 1)[1])
    raise ValueError(f"No WhiteLevel entry found in {xtekct_path}")


class NikonProjectionSource(TiffProjectionSource):
    """Projections and geometry of a Nikon scan, converted to transmission as CIL does.

    The geometry is read from the .xtekct with CIL's NikonDataReader; the projections are read from
    the TIFF files, not through CIL. By default the TIFFs are where the .xtekct says
    (``InputFolderName``, usually empty: the folder of the .xtekct). Raw counts below 1 are raised
    to 1 and then divided by ``WhiteLevel`` from the .xtekct, like NikonDataReader does.

    Use the ``*_recon.xtekct`` that Nikon's reconstruction writes next to the scan's own .xtekct: it
    holds the fitted rotation-axis offset, which CIL takes into the geometry.
    """

    def __init__(
        self,
        xtekct_path,
        tiff_dir=None,
        read_batch_size=20,
        processes=None,
    ):
        self.xtekct_path = Path(xtekct_path)
        if self.xtekct_path.suffix != ".xtekct":
            raise ValueError(f"Expected a Nikon .xtekct file, got {self.xtekct_path.name}.")

        reader = NikonDataReader(file_name=str(self.xtekct_path))
        if tiff_dir is None:
            tiff_dir = reader.tiff_directory_path

        super().__init__(
            tiff_dir=tiff_dir,
            read_batch_size=read_batch_size,
            processes=processes,
        )

        self.ag = reader.get_geometry()
        self.ig = self.ag.get_ImageGeometry()
        self._normalization_constant = read_nikon_white_level(self.xtekct_path)

    def get_geometries(self):
        return self.ag, self.ig

    def process_transmission_chunk(self, chunk: np.ndarray, start: int, end: int) -> np.ndarray:
        # Zero counts (dead pixels, fully blocked rays) would give log(0) = inf in the absorption.
        np.maximum(chunk, 1, out=chunk)
        return super().process_transmission_chunk(chunk, start, end)
