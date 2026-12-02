"""Nikon scans: geometry from the .xtekct file, projections from the TIFFs next to it."""

from pathlib import Path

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
    """Projections and geometry of a Nikon scan.

    The geometry is read from the .xtekct with CIL's NikonDataReader; the projections are read from
    the TIFF files (by default in the same folder), not through CIL. Raw counts are converted to
    transmission by dividing by ``WhiteLevel`` from the .xtekct, as NikonDataReader does.
    """

    def __init__(
        self,
        config_path,
        tiff_dir=None,
        read_batch_size=20,
        processes=None,
    ):
        self.config_path = Path(config_path)
        if self.config_path.suffix != ".xtekct":
            raise ValueError(f"Expected a Nikon .xtekct file, got {self.config_path.name}.")

        if tiff_dir is None:
            tiff_dir = self.config_path.parent

        super().__init__(
            tiff_dir=tiff_dir,
            read_batch_size=read_batch_size,
            processes=processes,
        )

        self.ag = NikonDataReader(file_name=str(self.config_path)).get_geometry()
        self.ig = self.ag.get_ImageGeometry()
        self._normalization_constant = read_nikon_white_level(self.config_path)

    def get_geometries(self):
        return self.ag, self.ig
