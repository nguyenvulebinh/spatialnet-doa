"""DOA-conditioned SpatialNet: an M-channel mixture plus a target azimuth, one waveform.

M is the microphone count of the array. The bundled example is a 4-microphone square.
"""

from .modeling_spatialnet import SpatialNetConfig, SpatialNetModel

__all__ = ["SpatialNetConfig", "SpatialNetModel"]
