from pathlib import Path

from cyclopts import App

from chunkct.recon import ChunkedCT
from chunkct.sources.nikon import NikonProjectionSource
from chunkct.sources.pickled import PickleTiffProjectionSource
from chunkct.sources.zeiss import ZeissProjectionSource

app = App(name="chunkct")


def parse_simple_slice(s: str) -> slice:
    parts = s.split(":")
    if len(parts) > 2:
        raise ValueError("Follow the format start:end")
    start, stop = (int(p) if p else None for p in parts)
    return slice(start, stop)


@app.default
def main(
    config_path: str | None = None,
    tiff_dir: str | None = None,
    output_dir: str = "out",
    angle_chunks: int = 1,
    recon_chunk_shape: str | None = None,
    vol_chunk_shape: str | None = None,
    read_batch_size: int = 20,
    processes: int | None = None,
    verbose: int | None = None,
    geometry_dir: str | None = None,
    recon_range: str | None = None,
    write_projections: int = 1,
    pad_factor: float | None = None,
):
    """
    Description
    -----------
    Perform chunked CT reconstruction using the CIL framework.
    The projections are split into `angle_chunks` chunks along the angle dimension, and the
    volume is reconstructed in blocks of `recon_chunk_shape`.

    Projections need to be written first to Zarr format:
        If reconstructing in parallel, this should be done before any reconstructions by calling with `write_projections=1`
        followed by running reconstructions afterwards with `write_projections=0` and appropriate `recon_range` for each reconstruct process.
        This is because each reconstruction process reads from the same Zarr chunks.

        If reconstructing sequentially, this is not needed.
        Although one should set `write_projections=0` if calling the function again to avoid repeating the writing.

    Parameters
    ----------
    config_path: str
        Path to the CT scan file: Nikon (.xtekct, projections from the TIFFs in `tiff_dir`) or
        ZEISS (.txrm, projections from the .txrm itself).
        If another format is needed, set `geometry_dir` in which the CIL AcquisitionGeometry needs to be saved in pickle fomat as 'ag.pkl'
        and the ImageGeometry as 'ig.pkl'.
    tiff_dir: str
        Path to directory of TIFF projections (uint16). For Nikon, defaults to the folder the .xtekct
        names (InputFolderName), usually its own folder. Required with `geometry_dir`; not used for
        ZEISS (.txrm).
    output_dir: str
        Directory where everything is outputted.
    angle_chunks: int
        How many chunks should the projections be evenly chunked along the angle dimension.
    recon_chunk_shape: str
        Shape of the volume block reconstructed by one FDK call, as z,y,x, e.g. 512,512,512.
        Required.
    vol_chunk_shape: str
        Chunk shape of recon.zarr on disk, as z,y,x, e.g. 128,128,128. Must divide
        `recon_chunk_shape` on every axis. Required.
    read_batch_size:
        Number of TIFFs per worker at a time during parallelized reading. Default 20.
        This only affects the writing of projections, that is, when `write_projections=1`.
    processes: int
        Number of processes for multiprocessing. None uses all available.
    verbose: int
        Level of intermediate output.
    geometry_dir: str
        See description under `config_path`.
    recon_range: str
        Volume chunks to reconstruct specified as start:end like Python indices (except no step).
        By default reconstructs nothing (so only relevant when writing projections with `write_projections=1`).
        Set to 'all' to reconstruct all chunks.
    write_projections: int
        Whether (1) or not (0) to write_projections. Setting to 0 is useful when having multiple instances reconstruct the full volume.
    pad_factor: float
        Horizontal edge padding of the projections as a fraction of their width. Default None does not do padding. A value of 0.25 is usually good.
    """
    print("-" * 60)
    print("Performing chunked CT with the configurations:")
    for k, v in locals().items():
        print(f"  {k}: {v}")
    print("-" * 60 + "\n")

    if recon_chunk_shape is None or vol_chunk_shape is None:
        raise ValueError("recon_chunk_shape and vol_chunk_shape are required, e.g. 512,512,512.")
    # ChunkedCT checks that both have three entries.
    recon_chunk_shape = tuple(int(d) for d in recon_chunk_shape.split(","))
    vol_chunk_shape = tuple(int(d) for d in vol_chunk_shape.split(","))

    if recon_range is None:
        do_reconstruct = False
    else:
        do_reconstruct = True
        recon_range = None if recon_range.lower() == "all" else parse_simple_slice(recon_range)

    write_projections = bool(write_projections)

    read_batch_size = 20 if read_batch_size is None else read_batch_size

    if config_path is not None and geometry_dir is not None:
        raise ValueError("Provide only one of config_path or geometry_dir.")

    if config_path is None and geometry_dir is None:
        raise ValueError("Either config_path or geometry_dir must be provided.")

    if config_path is not None and Path(config_path).suffix == ".txrm":
        if tiff_dir is not None:
            raise ValueError(
                "tiff_dir is not used for ZEISS (.txrm); the projections are in the file."
            )
        projection_source = ZeissProjectionSource(config_path)
    elif config_path is not None:
        projection_source = NikonProjectionSource(
            xtekct_path=config_path,
            tiff_dir=tiff_dir,
            read_batch_size=read_batch_size,
            processes=processes,
        )
    elif tiff_dir is None:
        raise ValueError("tiff_dir must be provided when using geometry_dir.")
    else:
        projection_source = PickleTiffProjectionSource(
            tiff_dir=tiff_dir,
            geometry_dir=geometry_dir,
            read_batch_size=read_batch_size,
            processes=processes,
        )

    processor = ChunkedCT(
        projection_source=projection_source,
        output_dir=output_dir,
        angle_chunks=angle_chunks,
        recon_chunk_shape=recon_chunk_shape,
        vol_chunk_shape=vol_chunk_shape,
        verbose=verbose,
        pad_factor=pad_factor,
    )
    if write_projections:
        processor.write_projection_chunks()

    if do_reconstruct:
        processor.reconstruct(chunks=recon_range, overwrite_on_mismatch=True)
