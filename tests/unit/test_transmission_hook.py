"""process_transmission_chunk gets the indices of the projections it is given (CPU only).

Corrections that differ per projection (e.g. ZEISS detector shifts) need to know which projections
a chunk holds. FDK is replaced by a stub, so this runs without a GPU.
"""

import numpy as np
from cil.framework import AcquisitionGeometry
from helpers import ArraySource

import chunkct.recon
from chunkct import ChunkedCT


class FakeFDK:
    def __init__(self, data, image_geometry, filter):
        self.ig = image_geometry

    def run(self, verbose=0):
        return self.ig.allocate(0)


class RecordingSource(ArraySource):
    def __init__(self, *args):
        super().__init__(*args)
        self.calls = []

    def process_transmission_chunk(self, chunk, start, end):
        self.calls.append((start, end, chunk.copy()))
        return super().process_transmission_chunk(chunk, start, end)


def test_hook_gets_indices_of_its_projections(tmp_path, monkeypatch):
    monkeypatch.setattr(chunkct.recon, "FDK", FakeFDK)
    n_angles = 10
    ag = (
        AcquisitionGeometry.create_Cone3D(
            source_position=[0, -100, 0], detector_position=[0, 100, 0]
        )
        .set_panel([4, 3])
        .set_angles(np.linspace(0, 360, n_angles, endpoint=False))
    )
    # Each projection filled with its own index + 1, so a chunk shows which projections it holds.
    projections = np.broadcast_to(
        np.arange(1, n_angles + 1, dtype=np.uint16)[:, None, None], ag.shape
    ).copy()
    source = RecordingSource(projections, ag, ag.get_ImageGeometry())
    ct = ChunkedCT(
        projection_source=source,
        output_dir=tmp_path,
        angle_chunks=3,  # 10 angles -> chunks of 4, 4, 2
        recon_chunk_shape=(4, 4, 4),
        vol_chunk_shape=(4, 4, 4),
        verbose=-1,
    )
    ct.write_projection_chunks()

    for i in range(ct.angle_chunks):
        ct.reconstruct_projection_chunk(ct.make_ig_chunk((0, 0, 0)), i)

    assert [(start, end) for start, end, _ in source.calls] == [(0, 4), (4, 8), (8, 10)]
    for start, end, chunk in source.calls:
        np.testing.assert_array_equal(chunk, projections[start:end])
