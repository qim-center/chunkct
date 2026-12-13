"""Compare a chunked reconstruction of a real scan with plain CIL FDK.

    python scripts/validate_against_cil.py nikon <scan.xtekct> <output_dir> [--angle-chunks 4 ...]
    python scripts/validate_against_cil.py zeiss <scan.txrm> <output_dir> [--angle-chunks 4 ...]

Runs on a GPU node, e.g. as an LSF job. Steps:

1. Chunked: chunkct's source for the scan -> ChunkedCT -> <output_dir>/recon.zarr
2. Reference: CIL's own reader for the scan reads ALL projections into memory as transmission
   -> plain, unchunked FDK -> <output_dir>/reference.zarr

Writes metrics.json and center-slice PNGs to <output_dir>/validation/.
The full reference needs all projections in RAM (~4 bytes x angles x pixels, times ~3).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import zarr
from cil.framework import AcquisitionData
from cil.io import NikonDataReader, ZEISSDataReader
from cil.processors import Padder, TransmissionAbsorptionConverter
from cil.recon import FDK
from cyclopts import App, Parameter

from chunkct import ChunkedCT, NikonProjectionSource, ProjectionSource, ZeissProjectionSource
from chunkct.sources.nikon import read_nikon_white_level

app = App(help=__doc__.split("\n\n")[0])


@Parameter(name="*")  # on the command line, each field is its own --option
@dataclass(kw_only=True)
class Chunking:
    """How the scan is chunked and filtered; the same for the chunked run and the reference."""

    angle_chunks: int = 4
    """Number of chunks the projections are split into along the angle axis."""
    recon_chunk_shape: str = "500,500,500"
    """Volume block reconstructed by one FDK call, as z,y,x."""
    vol_chunk_shape: str = "100,100,100"
    """Chunk shape of recon.zarr on disk, as z,y,x."""
    pad_factor: float | None = None
    """Horizontal edge padding as a fraction of the projection width (e.g. 0.25)."""
    filter: str = "ram-lak"
    """FDK filter."""


def parse_shape(s: str) -> tuple[int, int, int]:
    shape = tuple(int(v) for v in s.split(","))
    if len(shape) != 3:
        raise ValueError(f"Expected three comma-separated integers, got {s!r}")
    return shape


def run_chunked(source: ProjectionSource, output_dir: Path, chunking: Chunking) -> np.ndarray:
    ct = ChunkedCT(
        projection_source=source,
        output_dir=output_dir,
        angle_chunks=chunking.angle_chunks,
        recon_chunk_shape=parse_shape(chunking.recon_chunk_shape),
        vol_chunk_shape=parse_shape(chunking.vol_chunk_shape),
        verbose=0,
        pad_factor=chunking.pad_factor,
        filter=chunking.filter,
    )
    ct.write_projection_chunks()
    ct.reconstruct(overwrite_on_mismatch=True)
    return zarr.open_array(ct.recon_zarr_path, mode="r")[:]


def reference_fdk(transmission: AcquisitionData, ig, chunking: Chunking) -> np.ndarray:
    data = TransmissionAbsorptionConverter()(transmission)
    if chunking.pad_factor is not None:
        pad_width = round(chunking.pad_factor * data.get_dimension_size("horizontal"))
        data = Padder.edge(pad_width={"horizontal": pad_width})(data)
    data.reorder(order="tigre")
    return FDK(data, image_geometry=ig, filter=chunking.filter).run(verbose=0).as_array()


def compare(a: np.ndarray, ref: np.ndarray) -> dict:
    diff = np.abs(a - ref)
    dynamic_range = float(ref.max() - ref.min())
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "reference_range": dynamic_range,
        "max_abs_diff_rel_range": float(diff.max()) / dynamic_range,
        "mean_abs_diff_rel_range": float(diff.mean()) / dynamic_range,
    }


def save_center_slices(volumes: dict[str, np.ndarray], path: Path):
    import matplotlib.pyplot as plt

    names = list(volumes)
    fig, axes = plt.subplots(len(names), 3, figsize=(12, 4 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        v = volumes[name]
        center = [s // 2 for s in v.shape]
        slices = (v[center[0]], v[:, center[1]], v[:, :, center[2]])
        for col, (axis_name, sl) in enumerate(zip(("z", "y", "x"), slices, strict=True)):
            im = axes[row, col].imshow(sl, cmap="gray")
            axes[row, col].set_title(f"{name} — center {axis_name}")
            fig.colorbar(im, ax=axes[row, col], fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def validate(
    source: ProjectionSource,
    read_reference: Callable[[], AcquisitionData],
    scan_path: Path,
    output_dir: Path,
    chunking: Chunking,
    **extra_metrics,
):
    """Chunked reconstruction of `source` vs plain FDK of `read_reference()` (transmission)."""
    output_dir = Path(output_dir)
    report_dir = output_dir / "validation"
    report_dir.mkdir(parents=True, exist_ok=True)
    timings = {}

    # 1. chunked
    t = time.time()
    chunked = run_chunked(source, output_dir, chunking)
    timings["chunked_s"] = time.time() - t
    ag, ig = source.get_geometries()

    # 2. reference: all projections at once, with CIL's reader; same image geometry as chunked
    t = time.time()
    transmission = read_reference()
    timings["read_reference_s"] = time.time() - t
    t = time.time()
    ref = reference_fdk(transmission, ig, chunking)
    timings["reference_s"] = time.time() - t
    del transmission
    out = zarr.open_array(
        str(output_dir / "reference.zarr"), mode="w", shape=ref.shape, dtype=ref.dtype
    )
    out[:] = ref

    metrics = {
        "scan_path": str(scan_path),
        "source": type(source).__name__,
        "proj_shape": list(ag.shape),
        "volume_shape": list(ig.shape),
        **extra_metrics,
        "chunking": asdict(chunking),
        "chunked_vs_reference": compare(chunked, ref),
        "timings": timings,
    }
    print("chunked vs reference", json.dumps(metrics["chunked_vs_reference"], indent=2), flush=True)
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    volumes = {"chunked": chunked, "reference": ref, "|chunked - reference|": np.abs(chunked - ref)}
    save_center_slices(volumes, report_dir / "center_slices.png")
    print(f"Report written to {report_dir}")


@app.command
def nikon(xtekct_path: Path, output_dir: Path, chunking: Chunking | None = None):
    """Nikon scan: NikonProjectionSource vs CIL's NikonDataReader.

    The reference is what the reader returns by default: raw counts / WhiteLevel from the .xtekct.

    Parameters
    ----------
    xtekct_path
        Nikon .xtekct file; use the *_recon.xtekct, which holds the rotation-axis offset.
    output_dir
        New directory for all outputs (projections.zarr, recon.zarr, reference.zarr, report).
    """

    def read_reference():  # transmission: divided by WhiteLevel
        return NikonDataReader(file_name=str(xtekct_path)).read()

    validate(
        NikonProjectionSource(xtekct_path),
        read_reference,
        xtekct_path,
        output_dir,
        chunking or Chunking(),
        white_level=read_nikon_white_level(xtekct_path),
    )


@app.command
def zeiss(txrm_path: Path, output_dir: Path, chunking: Chunking | None = None):
    """ZEISS scan: ZeissProjectionSource vs CIL's ZEISSDataReader.

    CIL's reader needs the dxchange package (in the dev environment). The source applies the
    detector shifts as CIL does (shift_method="cil") instead of its default, sub-pixel shifts.

    Parameters
    ----------
    txrm_path
        ZEISS .txrm file.
    output_dir
        New directory for all outputs (projections.zarr, recon.zarr, reference.zarr, report).
    """

    def read_reference():  # transmission: divided by the reference image and shifted
        return ZEISSDataReader(file_name=str(txrm_path)).read()

    validate(
        ZeissProjectionSource(txrm_path, shift_method="cil"),
        read_reference,
        txrm_path,
        output_dir,
        chunking or Chunking(),
    )


if __name__ == "__main__":
    app()
