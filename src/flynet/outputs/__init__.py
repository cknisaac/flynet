"""Swappable 3D MuJoCo biomechanical, headless VNC motor, and direct DN output ports."""
from __future__ import annotations

from typing import Any

from flynet.outputs.dn_direct import DirectDNNeuralInterfacePort
from flynet.outputs.vnc_motor import HeadlessVNCMotorPort
from flynet.types import BodyMode

try:
    from flynet.outputs.mujoco_body import MuJoCoFlyBodyPort, build_male_fly_mjcf_xml
except ImportError:  # pragma: no cover - allow headless usage without mujoco installed
    MuJoCoFlyBodyPort = None  # type: ignore[assignment,misc]
    build_male_fly_mjcf_xml = None  # type: ignore[assignment]


def create_output_port(
    mode: BodyMode,
    engine: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Factory instantiating the requested FlyNet `BodyMode` output adapter."""
    if mode in ("mujoco_treadmill", "mujoco_terrain"):
        if MuJoCoFlyBodyPort is None:
            raise ImportError(
                f"Body mode {mode!r} requires `mujoco` to be installed. "
                "Use 'vnc_motor' or 'dn_direct' for headless execution."
            )
        return MuJoCoFlyBodyPort(engine=engine, mode=mode, **kwargs)
    if mode == "vnc_motor":
        return HeadlessVNCMotorPort(engine=engine, **kwargs)
    if mode == "dn_direct":
        return DirectDNNeuralInterfacePort(engine=engine, **kwargs)
    raise ValueError(
        f"Unknown body mode {mode!r}; expected 'mujoco_treadmill', 'mujoco_terrain', 'vnc_motor', or 'dn_direct'"
    )


__all__ = [
    "MuJoCoFlyBodyPort",
    "HeadlessVNCMotorPort",
    "DirectDNNeuralInterfacePort",
    "build_male_fly_mjcf_xml",
    "create_output_port",
]
