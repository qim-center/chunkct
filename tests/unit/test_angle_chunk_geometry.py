"""Geometry of the angle chunks (CPU only, no reconstruction).

Each angle chunk is reconstructed with a copy of the full AcquisitionGeometry holding only its
angles. Everything else about the angles must carry over: ZEISS geometries from CIL are in
radians, and CIL's set_angles silently falls back to degrees and initial_angle 0.
"""

import numpy as np
import pytest
from cil.framework import AcquisitionGeometry
from helpers import ArraySource

from chunkct import ChunkedCT


@pytest.mark.parametrize(
    ("angles", "unit", "initial_angle"),
    [
        (np.linspace(0, 360, 10, endpoint=False), "degree", 0.0),
        (np.linspace(-np.pi, np.pi, 10), "radian", 0.0),  # like ZEISSDataReader
        (np.linspace(0, 360, 10, endpoint=False), "degree", 12.5),
    ],
    ids=["degree", "radian", "initial_angle"],
)
def test_angle_chunks_keep_angle_settings(tmp_path, angles, unit, initial_angle):
    ag = (
        AcquisitionGeometry.create_Cone3D(
            source_position=[0, -100, 0], detector_position=[0, 100, 0]
        )
        .set_panel([8, 8])
        .set_angles(angles, initial_angle=initial_angle, angle_unit=unit)
    )
    ct = ChunkedCT(
        projection_source=ArraySource(np.zeros(ag.shape, np.uint16), ag, ag.get_ImageGeometry()),
        output_dir=tmp_path,
        angle_chunks=3,  # 10 angles -> chunks of 4, 4, 2
        recon_chunk_shape=(8, 8, 8),
        vol_chunk_shape=(8, 8, 8),
        verbose=-1,
    )

    chunk_angles = []
    for i in range(ct.angle_chunks):
        cfg = ct.make_ag_chunk(i).config.angles
        assert cfg.angle_unit == unit
        assert cfg.initial_angle == initial_angle
        chunk_angles.append(cfg.angle_data)
    np.testing.assert_array_equal(np.concatenate(chunk_angles), ag.config.angles.angle_data)
