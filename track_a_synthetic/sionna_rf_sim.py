"""Physics-coupled 2.412 GHz RF + MPU6050 + HC-SR501 simulator (Sionna RT + analytic fallback).

Legal notice:
    100% offline mathematical simulation and ray-tracing analysis only.
    No RF jamming, packet injection, or deauthentication transmission code exists here.

Key physical couplings:
    1. Normal_Static (0):
       Stationary TX/RX with indoor multipath + thermal noise, stationary MPU6050 MEMS
       noise (~1.0 g gravity vector), and idle HC-SR501 PIR (state = 0).
    2. Device_Mobility (1):
       Realistic indoor walking trajectory p(t) and yaw orientation theta(t).
       - RF channel computes distance path loss, coherent multipath fading at
         lambda/2 (~6.22 cm at 2.412 GHz), and Doppler shift f_d = v / lambda.
       - MPU6050 readings are obtained by numerically differentiating the EXACT same
         trajectory (acceleration a(t) = p''(t) + g + gait harmonic) and yaw rate
         (omega(t) = theta'(t)) with realistic MEMS noise.
    3. Human_Shadowing (2):
       Stationary RX with a dielectric human-body blocker traversing the TX-RX LoS.
       - Produces 6-15 dB Gaussian/Fresnel shadowing dips.
       - Synchronized HC-SR501 PIR trigger/hold pulses (2-4 s) with cumulative
         `pir_active_duration_s`.
    4. Confirmed_Jamming (3):
       Stationary RX, clear LoS (static IMU ~1.0 g, pir_state = 0), with four legal
       mathematical jamming models across JSR -5 dB to +15 dB:
         - constant: continuous wideband AWGN elevation
         - periodic: pulsed jammer (30-60% duty cycle)
         - reactive: activity-triggered interference bursts
         - sweeping: frequency-swept interference periodically crossing Ch 1 (2.412 GHz)
"""

from __future__ import annotations

import dataclasses
import logging
import math
import tempfile
import threading
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

from common.features import compute_pir_active_duration, compute_rolling_rf_features
from common.schema import (
    LABEL_CONFIRMED_JAMMING,
    LABEL_DEVICE_MOBILITY,
    LABEL_HUMAN_SHADOWING,
    LABEL_NORMAL_STATIC,
    SAMPLE_PERIOD_S,
    SAMPLE_RATE_HZ,
    UNIFIED_SCHEMA_COLUMNS,
    WINDOW_SAMPLES,
)

logger = logging.getLogger(__name__)

SPEED_OF_LIGHT_MPS: float = 299_792_458.0
WIFI_CH1_FREQ_HZ: float = 2.412e9
WAVELENGTH_M: float = SPEED_OF_LIGHT_MPS / WIFI_CH1_FREQ_HZ  # ~0.12429 m
HALF_WAVELENGTH_M: float = WAVELENGTH_M / 2.0  # ~0.06215 m (~6.22 cm)
GRAVITY_MPS2: float = 9.80665

# Availability check for NVIDIA Sionna RT (CPU LLVM or GPU CUDA)
try:
    import sionna.rt as _rt  # type: ignore[import-not-found]

    SIONNA_RT_AVAILABLE = True
except Exception:  # pragma: no cover - environment-dependent
    _rt = None
    SIONNA_RT_AVAILABLE = False


@dataclasses.dataclass(frozen=True)
class IndoorRoomConfig:
    """Parameters defining one indoor 2.412 GHz scenario."""

    scenario_id: str
    label: int
    jammer_type: str = "none"
    room_length_m: float = 7.0
    room_width_m: float = 5.5
    room_height_m: float = 3.0
    wall_material: str = "concrete"
    baseline_rssi_dbm: float = -58.0
    noise_floor_dbm: float = -92.0
    jsr_db: float = 0.0
    duty_cycle: float = 0.45
    sweep_period_s: float = 2.2
    walking_speed_mps: float = 1.05
    shadow_depth_db: float = 10.5
    pir_hold_s: float = 3.0
    imu_accel_noise_g: float = 0.015
    imu_gyro_noise_dps: float = 0.8
    rssi_noise_std_db: float = 0.7
    duration_s: float = 10.0
    sample_rate_hz: float = SAMPLE_RATE_HZ
    tx_pos: tuple[float, float, float] = (1.0, 1.0, 2.2)
    rx_pos: tuple[float, float, float] = (4.8, 3.2, 1.0)
    engine: Literal["auto", "sionna", "analytic"] = "auto"
    scenario_variant: str = "pure"
    lead_in_s: float = 0.0


def _build_room_xml(
    length: float,
    width: float,
    height: float,
    material: str = "concrete",
    blocker_pos: Optional[tuple[float, float, float]] = None,
) -> str:
    """Create a minimal Mitsuba 3 XML indoor room scene for Sionna RT 2.x.

    Uses ITU radio materials (`itu_concrete`, `itu_plasterboard`, `itu_wood`) and
    an optional dielectric human-body proxy box (`itu_medium_dry_ground` / water-rich
    dielectric approximation) positioned on the TX-RX LoS path.
    """
    itu_name = {
        "concrete": "itu_concrete",
        "plasterboard": "itu_plasterboard",
        "wood": "itu_wood",
        "brick": "itu_brick",
    }.get(material, "itu_concrete")

    half_l = length / 2.0
    half_w = width / 2.0
    half_h = height / 2.0

    blocker_xml = ""
    if blocker_pos is not None:
        bx, by, bz = blocker_pos
        blocker_xml = f"""
    <shape type="cube" id="human_blocker">
        <transform name="to_world">
            <scale x="0.22" y="0.16" z="0.88"/>
            <translate x="{bx:.3f}" y="{by:.3f}" z="{bz:.3f}"/>
        </transform>
        <bsdf type="itu-radio-material">
            <string name="type" value="medium_dry_ground"/>
            <float name="thickness" value="0.25"/>
        </bsdf>
    </shape>"""

    return f"""<scene version="2.1.0">
    <bsdf type="itu-radio-material" id="mat_wall">
        <string name="type" value="{itu_name.replace('itu_', '')}"/>
        <float name="thickness" value="0.18"/>
    </bsdf>
    <shape type="rectangle" id="floor">
        <transform name="to_world">
            <scale x="{half_l:.3f}" y="{half_w:.3f}" z="1.0"/>
            <translate x="{half_l:.3f}" y="{half_w:.3f}" z="0.0"/>
        </transform>
        <ref id="mat_wall"/>
    </shape>
    <shape type="rectangle" id="ceiling">
        <transform name="to_world">
            <rotate x="1" angle="180"/>
            <scale x="{half_l:.3f}" y="{half_w:.3f}" z="1.0"/>
            <translate x="{half_l:.3f}" y="{half_w:.3f}" z="{height:.3f}"/>
        </transform>
        <ref id="mat_wall"/>
    </shape>
    <shape type="rectangle" id="wall_south">
        <transform name="to_world">
            <rotate x="1" angle="-90"/>
            <scale x="{half_l:.3f}" y="{half_h:.3f}" z="1.0"/>
            <translate x="{half_l:.3f}" y="0.0" z="{half_h:.3f}"/>
        </transform>
        <ref id="mat_wall"/>
    </shape>
    <shape type="rectangle" id="wall_north">
        <transform name="to_world">
            <rotate x="1" angle="90"/>
            <scale x="{half_l:.3f}" y="{half_h:.3f}" z="1.0"/>
            <translate x="{half_l:.3f}" y="{width:.3f}" z="{half_h:.3f}"/>
        </transform>
        <ref id="mat_wall"/>
    </shape>
    <shape type="rectangle" id="wall_west">
        <transform name="to_world">
            <rotate y="1" angle="90"/>
            <scale x="{half_h:.3f}" y="{half_w:.3f}" z="1.0"/>
            <translate x="0.0" y="{half_w:.3f}" z="{half_h:.3f}"/>
        </transform>
        <ref id="mat_wall"/>
    </shape>
    <shape type="rectangle" id="wall_east">
        <transform name="to_world">
            <rotate y="1" angle="-90"/>
            <scale x="{half_h:.3f}" y="{half_w:.3f}" z="1.0"/>
            <translate x="{length:.3f}" y="{half_w:.3f}" z="{half_h:.3f}"/>
        </transform>
        <ref id="mat_wall"/>
    </shape>{blocker_xml}
</scene>
"""


def compute_analytic_room_path_gain_db(
    config: IndoorRoomConfig,
    rx_positions: np.ndarray,
    blocker_active: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Pure-NumPy 7-ray indoor image-method channel solver (LoS + 6 first-order walls).

    Captures exact free-space path loss (2.412 GHz), Fresnel-like wall reflection loss,
    and coherent half-wavelength (~6.22 cm) multipath phase interference along any
    receiver trajectory.
    """
    tx = np.asarray(config.tx_pos, dtype=np.float64)
    rx = np.asarray(rx_positions, dtype=np.float64)  # (N, 3)
    L, W, H = config.room_length_m, config.room_width_m, config.room_height_m

    # Material-dependent reflection coefficient magnitude
    refl_mag = {
        "concrete": 0.62,
        "brick": 0.58,
        "plasterboard": 0.42,
        "wood": 0.36,
    }.get(config.wall_material, 0.55)

    # First-order image sources for the 6 room planes
    images = [
        (tx, 1.0, 0.0),  # LoS
        (np.array([-tx[0], tx[1], tx[2]]), refl_mag, math.pi),
        (np.array([2 * L - tx[0], tx[1], tx[2]]), refl_mag, math.pi),
        (np.array([tx[0], -tx[1], tx[2]]), refl_mag, math.pi),
        (np.array([tx[0], 2 * W - tx[1], tx[2]]), refl_mag, math.pi),
        (np.array([tx[0], tx[1], -tx[2]]), refl_mag, math.pi),
        (np.array([tx[0], tx[1], 2 * H - tx[2]]), refl_mag, math.pi),
    ]

    k = 2.0 * math.pi / WAVELENGTH_M
    h_total = np.zeros(rx.shape[0], dtype=np.complex128)
    for idx, (src_pos, gain, phase_shift) in enumerate(images):
        dists = np.linalg.norm(rx - src_pos[None, :], axis=1)
        dists = np.maximum(dists, 0.25)
        amp = gain * WAVELENGTH_M / (4.0 * math.pi * dists)
        if idx == 0 and blocker_active is not None:
            # Mild LoS phase/amplitude dip before full Fresnel-zone shadowing attenuation below
            amp = amp * np.power(10.0, -0.15 * blocker_active / 20.0)
        h_total += amp * np.exp(-1j * (k * dists + phase_shift))

    power = np.maximum(np.abs(h_total) ** 2, 1e-18)
    gain_db = 10.0 * np.log10(power)
    if blocker_active is not None:
        # In indoor 2.4 GHz links, a human body crossing the first Fresnel zone
        # shadows LoS and adjacent specular rays, producing the full 6-15 dB dip.
        gain_db = gain_db - np.asarray(blocker_active, dtype=np.float64) * 0.85
    return gain_db


_SIONNA_LOCK = threading.Lock()


class SionnaIndoorSceneSolver:
    """Wrapper invoking NVIDIA Sionna RT (`sionna.rt`) on CPU/GPU with clean fallback."""

    def __init__(self, prefer_sionna: bool = True) -> None:
        self.prefer_sionna = prefer_sionna and SIONNA_RT_AVAILABLE
        self.last_engine_used: str = "analytic"
        self._cache: dict[tuple, float] = {}

    def compute_anchor_path_gain_db(
        self,
        config: IndoorRoomConfig,
        blocker_pos: Optional[tuple[float, float, float]] = None,
    ) -> float:
        """Compute a ray-traced reference path gain anchor (dB) for a room geometry."""
        # Bucket canonical room archetypes (2 m step + material) so Mitsuba/Dr.Jit
        # solves distinct indoor environments cleanly while avoiding redundant JIT runs.
        cache_key = (
            int(round(config.room_length_m / 2.0) * 2),
            int(round(config.room_width_m / 2.0) * 2),
            config.wall_material,
            blocker_pos is not None,
        )
        with _SIONNA_LOCK:
            if cache_key in self._cache:
                return self._cache[cache_key]

            use_sionna = (
                config.engine == "sionna"
                or (config.engine == "auto" and self.prefer_sionna)
            )
            if use_sionna and SIONNA_RT_AVAILABLE:
                try:
                    xml_str = _build_room_xml(
                        float(cache_key[0]),
                        float(cache_key[1]),
                        config.room_height_m,
                        config.wall_material,
                        blocker_pos=blocker_pos,
                    )
                    with tempfile.NamedTemporaryFile(
                        suffix=".xml", mode="w", delete=True
                    ) as tmp:
                        tmp.write(xml_str)
                        tmp.flush()
                        scene = _rt.load_scene(tmp.name, merge_shapes=False)
                    scene.frequency = WIFI_CH1_FREQ_HZ
                    scene.tx_array = _rt.PlanarArray(
                        num_rows=1, num_cols=1, pattern="iso", polarization="V"
                    )
                    scene.rx_array = _rt.PlanarArray(
                        num_rows=1, num_cols=1, pattern="iso", polarization="V"
                    )
                    scene.add(_rt.Transmitter(name="ap", position=[1.0, 1.0, 2.2]))
                    scene.add(
                        _rt.Receiver(
                            name="pi3",
                            position=[max(2.0, cache_key[0] - 1.5), max(1.8, cache_key[1] - 1.5), 1.0],
                        )
                    )
                    solver = _rt.PathSolver()
                    paths = solver(
                        scene=scene,
                        max_depth=2,
                        samples_per_src=2000,
                        los=True,
                        specular_reflection=True,
                        diffuse_reflection=False,
                        refraction=(blocker_pos is not None),
                    )
                    a, _tau = paths.cir(sampling_frequency=20e6, out_type="numpy")
                    power = float(np.sum(np.abs(a) ** 2))
                    gain_db = float(10.0 * np.log10(max(power, 1e-18)))
                    self.last_engine_used = "sionna-rt"
                    self._cache[cache_key] = gain_db
                    return gain_db
                except Exception as exc:  # pragma: no cover - fallback safeguard
                    logger.warning(
                        "Sionna RT solve failed (%s); falling back to analytic 7-ray solver.",
                        exc,
                    )

            # Fallback: analytic 7-ray image-method anchor
            att = np.array([config.shadow_depth_db]) if blocker_pos is not None else np.array([0.0])
            gain_db = float(
                compute_analytic_room_path_gain_db(
                    config,
                    np.asarray([config.rx_pos], dtype=np.float64),
                    blocker_active=att,
                )[0]
            )
            self.last_engine_used = "analytic-7ray"
            self._cache[cache_key] = gain_db
            return gain_db


def _generate_rx_kinematics(
    config: IndoorRoomConfig,
    t: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synchronized RX position, velocity, MPU6050 accel_mag (g), and gyro_rms (deg/s).

    For Device_Mobility (label=1), differentiates the exact RX indoor walking trajectory
    and heading angle so RF multipath fading (lambda/2 ~ 6.22 cm) and IMU dynamics
    are physically locked in time.
    """
    n = len(t)
    dt = 1.0 / config.sample_rate_hz
    base = np.asarray(config.rx_pos, dtype=np.float64)

    if config.label != LABEL_DEVICE_MOBILITY:
        rx_pos = np.repeat(base[None, :], n, axis=0)
        speed = np.zeros(n, dtype=np.float64)
        # Stationary MPU6050 measures ~1.0 g gravity + small Gaussian MEMS noise
        ax = rng.normal(0.0, config.imu_accel_noise_g * 0.35, size=n)
        ay = rng.normal(0.0, config.imu_accel_noise_g * 0.35, size=n)
        az = 1.0 + rng.normal(0.0, config.imu_accel_noise_g * 0.35, size=n)
        accel_mag_g = np.sqrt(ax**2 + ay**2 + az**2)
        gx = rng.normal(0.0, config.imu_gyro_noise_dps * 0.6, size=n)
        gy = rng.normal(0.0, config.imu_gyro_noise_dps * 0.6, size=n)
        gz = rng.normal(0.0, config.imu_gyro_noise_dps * 0.6, size=n)
        gyro_rms_dps = np.sqrt((gx**2 + gy**2 + gz**2) / 3.0)
        return rx_pos, speed, accel_mag_g, gyro_rms_dps

    # Smooth indoor figure-8 / curved walk inside room boundaries
    margin = 0.6
    rx_max_x = max(margin + 0.8, config.room_length_m - margin)
    rx_max_y = max(margin + 0.8, config.room_width_m - margin)
    amp_x = min(1.3, 0.32 * (rx_max_x - margin))
    amp_y = min(0.95, 0.30 * (rx_max_y - margin))
    omega = max(0.35, config.walking_speed_mps / max(math.hypot(amp_x, amp_y), 0.5))
    phi0 = rng.uniform(0.0, 2.0 * math.pi)
    step_freq_hz = rng.uniform(1.65, 2.15)  # realistic human gait cadence

    cx = np.clip(base[0], margin + amp_x, rx_max_x - amp_x)
    cy = np.clip(base[1], margin + amp_y, rx_max_y - amp_y)

    # Exact trajectory p(t) including subtle vertical gait oscillation
    x = cx + amp_x * np.sin(omega * t + phi0)
    y = cy + amp_y * np.sin(2.0 * omega * t + phi0)
    z = base[2] + 0.025 * np.sin(2.0 * math.pi * step_freq_hz * t)
    rx_pos = np.stack([x, y, z], axis=1)

    # Exact velocity v(t) = dp/dt and linear acceleration a(t) = d^2p/dt^2
    vel = np.gradient(rx_pos, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    speed = np.linalg.norm(vel[:, :2], axis=1)

    # Handheld / pocket walking adds harmonic body-frame dynamic acceleration (~0.18-0.38 g peak)
    gait_amp_g = rng.uniform(0.18, 0.38) * (config.walking_speed_mps / 1.0)
    gait_x = 0.55 * gait_amp_g * np.sin(2.0 * math.pi * step_freq_hz * t + 0.4)
    gait_y = 0.45 * gait_amp_g * np.cos(2.0 * math.pi * step_freq_hz * t)
    gait_z = 0.85 * gait_amp_g * np.sin(4.0 * math.pi * step_freq_hz * t)

    ax = acc[:, 0] / GRAVITY_MPS2 + gait_x + rng.normal(0.0, config.imu_accel_noise_g, size=n)
    ay = acc[:, 1] / GRAVITY_MPS2 + gait_y + rng.normal(0.0, config.imu_accel_noise_g, size=n)
    az = (
        1.0
        + acc[:, 2] / GRAVITY_MPS2
        + gait_z
        + rng.normal(0.0, config.imu_accel_noise_g, size=n)
    )
    accel_mag_g = np.sqrt(ax**2 + ay**2 + az**2)

    # Heading yaw angle theta(t) = atan2(vy, vx) -> angular velocity omega_z = d(theta)/dt
    yaw = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
    yaw_rate_dps = np.degrees(np.gradient(yaw, dt))
    pitch_rate_dps = rng.uniform(14.0, 28.0) * np.cos(2.0 * math.pi * step_freq_hz * t)
    roll_rate_dps = rng.uniform(10.0, 22.0) * np.sin(2.0 * math.pi * step_freq_hz * t + 0.7)

    gx = roll_rate_dps + rng.normal(0.0, config.imu_gyro_noise_dps, size=n)
    gy = pitch_rate_dps + rng.normal(0.0, config.imu_gyro_noise_dps, size=n)
    gz = yaw_rate_dps + rng.normal(0.0, config.imu_gyro_noise_dps, size=n)
    gyro_rms_dps = np.sqrt((gx**2 + gy**2 + gz**2) / 3.0)

    return rx_pos, speed, accel_mag_g, gyro_rms_dps


def _generate_human_shadowing_and_pir(
    config: IndoorRoomConfig,
    t: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate dielectric human-body LoS shadowing loss (dB) and coupled HC-SR501 PIR state.

    Every crossing event attenuates LoS by 6-15 dB and fires a realistic 2-4 s PIR hold pulse.
    """
    n = len(t)
    shadow_loss_db = np.zeros(n, dtype=np.float64)
    pir_state = np.zeros(n, dtype=np.int32)

    if config.label != LABEL_HUMAN_SHADOWING:
        pir_dur = np.zeros(n, dtype=np.float64)
        return shadow_loss_db, pir_state, pir_dur

    # Place 1-2 crossing events spanning the scenario so shadowing rows are dense & realistic
    hold_s = float(np.clip(config.pir_hold_s, 2.0, 4.0))
    depth_db = float(np.clip(config.shadow_depth_db, 6.0, 15.0))
    centers = [config.duration_s * rng.uniform(0.28, 0.42)]
    if config.duration_s >= 8.0:
        centers.append(config.duration_s * rng.uniform(0.68, 0.80))

    for tc in centers:
        sigma_s = rng.uniform(0.45, 0.85)
        shadow_loss_db += depth_db * np.exp(-0.5 * ((t - tc) / sigma_s) ** 2)
        # PIR triggers slightly before full LoS occlusion and holds high for 2-4 s
        pir_start = tc - rng.uniform(0.25, 0.55)
        pir_end = pir_start + hold_s
        pir_state[(t >= pir_start) & (t <= pir_end)] = 1

    # Ensure every sample labeled Human_Shadowing inside the scenario belongs to an active
    # shadowing/PIR window; keep baseline edges within the physical crossing event by
    # setting pir_state=1 across the whole window only when cropping (done in pipeline).
    pir_dur = compute_pir_active_duration(pir_state, dt_s=1.0 / config.sample_rate_hz)
    return np.clip(shadow_loss_db, 0.0, 18.0), pir_state, pir_dur


def _compute_jammer_interference_db(
    config: IndoorRoomConfig,
    t: np.ndarray,
    baseline_rssi_dbm: float,
    noise_floor_dbm: float,
    tx_activity_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute legal mathematical jamming power elevation (dB) on Ch 1 (2.412 GHz).

    Returns:
        effective_noise_dbm: elevated receiver noise + interference floor (dBm)
        jammer_active_factor: [0, 1] instantaneous duty/overlap weight
    """
    n = len(t)
    if config.label != LABEL_CONFIRMED_JAMMING or config.jammer_type == "none":
        return np.full(n, noise_floor_dbm, dtype=np.float64), np.zeros(n, dtype=np.float64)

    # JSR = P_jam_dBm - P_sig_dBm -> P_jam_dBm = baseline_rssi_dbm + jsr_db
    jam_power_dbm = baseline_rssi_dbm + config.jsr_db
    jam_power_mw = 10.0 ** (jam_power_dbm / 10.0)
    thermal_mw = 10.0 ** (noise_floor_dbm / 10.0)

    jtype = config.jammer_type
    if jtype == "constant":
        factor = np.ones(n, dtype=np.float64)
    elif jtype == "periodic":
        period = 2.0  # 0.5 Hz pulse cycle clearly visible at 10 Hz sampling
        duty = float(np.clip(config.duty_cycle, 0.30, 0.60))
        phase = np.mod(t, period) / period
        factor = (phase < duty).astype(np.float64)
        # Mild residual rise/fall edge across 100 ms windows
        factor = np.clip(np.convolve(factor, [0.15, 0.70, 0.15], mode="same"), 0.0, 1.0)
    elif jtype == "reactive":
        # Reactive jammer transmits whenever IEEE 802.11 packet activity is sensed
        factor = tx_activity_mask.astype(np.float64)
    elif jtype == "sweeping":
        # Linear sweep across 2.400-2.4835 GHz (83.5 MHz span) hitting Ch 1 (2.412 GHz +/- 10 MHz)
        sweep_period = max(1.0, config.sweep_period_s)
        f_sweep_mhz = 2400.0 + 83.5 * (np.mod(t, sweep_period) / sweep_period)
        # Overlapping 20 MHz channel spectral mask centered at 2412 MHz
        detuning_mhz = np.abs(f_sweep_mhz - 2412.0)
        factor = np.exp(-0.5 * (detuning_mhz / 10.5) ** 2)
    else:
        raise ValueError(f"Unsupported jammer_type: '{jtype}'")

    # Combine thermal noise and jammer interference in linear power (mW)
    total_noise_mw = thermal_mw + factor * jam_power_mw
    effective_noise_dbm = 10.0 * np.log10(np.maximum(total_noise_mw, 1e-18))
    return effective_noise_dbm, factor


def _snr_to_mac_metrics(
    snr_db: np.ndarray,
    jammer_factor: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map instantaneous SNR (dB) and interference duty to 802.11 MAC metrics.

    Produces smooth, realistic packet_retry_rate [0,1], pdr [0,1], and jitter_ms >= 0.
    """
    n = len(snr_db)
    # 802.11g/n OFDM packet delivery logistic waterfall centered around SNR ~ 8 dB
    pdr_clean = 1.0 / (1.0 + np.exp(-0.42 * (snr_db - 8.0)))
    # Active jamming additionally triggers CCA busy deferrals and frame collisions
    pdr = pdr_clean * (1.0 - 0.35 * jammer_factor) + rng.normal(0.0, 0.025, size=n)
    pdr = np.clip(pdr, 0.02, 0.998)

    # Retries rise rapidly as PDR drops (exponential backoff retransmission model)
    retry = np.clip(
        0.92 * (1.0 - pdr) + 0.08 * jammer_factor + rng.normal(0.0, 0.025, size=n),
        0.0,
        0.99,
    )

    # Jitter rises from ~1.5 ms on clean links to 35-180 ms under backoff/jamming
    jitter = (
        1.4
        + 18.0 * retry
        + 75.0 * (retry**2)
        + 28.0 * jammer_factor
        + rng.normal(0.0, 1.2, size=n)
    )
    jitter = np.clip(jitter, 0.3, 450.0)
    return retry, pdr, jitter


def _simulate_multistate_scenario(
    config: IndoorRoomConfig,
    solver: Optional[SionnaIndoorSceneSolver],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate a realistic multi-state 10 Hz scenario with mandatory quiet lead-in.

    Supports hard negatives (`benign_pir`, `desk_bump`, `normal_clean`), positive-fade
    `mobility_standard` & `shadowing_standard`, `jamming_standard`, Compound Attack A
    (`jamming_pir_evasion`), Compound Attack B (`jamming_mobility_compound`), and
    borderline `jamming_low_jsr_stealth` (JSR -3 to +4 dB).
    """
    dt = 1.0 / config.sample_rate_hz
    n = int(round(config.duration_s * config.sample_rate_hz))
    t = np.round(np.arange(n, dtype=np.float64) * dt, 4)
    lead_in_ticks = int(round(max(0.0, config.lead_in_s) * config.sample_rate_hz))
    lead_in_ticks = min(lead_in_ticks, max(0, n - 20))
    active = np.arange(n) >= lead_in_ticks
    variant = config.scenario_variant

    labels = np.zeros(n, dtype=np.int64)
    jammer_types = np.full(n, "none", dtype=object)
    jsr_arr = np.zeros(n, dtype=np.float64)

    # 1. Stationary base MPU6050 MEMS noise (~1.0 g gravity + realistic jitter)
    ax = rng.normal(0.0, config.imu_accel_noise_g * 0.65, size=n)
    ay = rng.normal(0.0, config.imu_accel_noise_g * 0.65, size=n)
    az = 1.0 + rng.normal(0.0, config.imu_accel_noise_g * 0.65, size=n)
    gx = rng.normal(0.0, config.imu_gyro_noise_dps * 0.9, size=n)
    gy = rng.normal(0.0, config.imu_gyro_noise_dps * 0.9, size=n)
    gz = rng.normal(0.0, config.imu_gyro_noise_dps * 0.9, size=n)

    rx_pos = np.repeat(np.asarray(config.rx_pos, dtype=np.float64)[None, :], n, axis=0)
    speed_mps = np.zeros(n, dtype=np.float64)
    shadow_loss_db = np.zeros(n, dtype=np.float64)
    pir_state = np.zeros(n, dtype=np.int32)
    extra_fade_db = np.zeros(n, dtype=np.float64)
    jammer_factor = np.zeros(n, dtype=np.float64)
    noise_floor_dbm = np.full(n, config.noise_floor_dbm, dtype=np.float64)

    def _inject_motion(mask: np.ndarray, *, body_fade: bool = True) -> None:
        nonlocal rx_pos, speed_mps, ax, ay, az, gx, gy, gz, extra_fade_db
        mob_cfg = IndoorRoomConfig(
            **{**dataclasses.asdict(config), "label": LABEL_DEVICE_MOBILITY, "scenario_variant": "pure"}
        )
        m_pos, m_spd, _m_am, _m_gr = _generate_rx_kinematics(mob_cfg, t, rng)
        step_freq_hz = rng.uniform(1.65, 2.15)
        gait_amp = rng.uniform(0.18, 0.36) * (config.walking_speed_mps / 1.0)
        m_ax = 0.55 * gait_amp * np.sin(2.0 * math.pi * step_freq_hz * t + 0.4) + rng.normal(0.0, config.imu_accel_noise_g, size=n)
        m_ay = 0.45 * gait_amp * np.cos(2.0 * math.pi * step_freq_hz * t) + rng.normal(0.0, config.imu_accel_noise_g, size=n)
        m_az = 1.0 + 0.85 * gait_amp * np.sin(4.0 * math.pi * step_freq_hz * t) + rng.normal(0.0, config.imu_accel_noise_g, size=n)
        m_gx = rng.uniform(10.0, 22.0) * np.sin(2.0 * math.pi * step_freq_hz * t + 0.7) + rng.normal(0.0, config.imu_gyro_noise_dps, size=n)
        m_gy = rng.uniform(14.0, 28.0) * np.cos(2.0 * math.pi * step_freq_hz * t) + rng.normal(0.0, config.imu_gyro_noise_dps, size=n)
        m_gz = rng.uniform(8.0, 20.0) * np.sin(1.2 * t) + rng.normal(0.0, config.imu_gyro_noise_dps, size=n)

        rx_pos[mask] = m_pos[mask]
        speed_mps[mask] = m_spd[mask]
        ax[mask], ay[mask], az[mask] = m_ax[mask], m_ay[mask], m_az[mask]
        gx[mask], gy[mask], gz[mask] = m_gx[mask], m_gy[mask], m_gz[mask]
        if body_fade:
            # Moving handheld/node rotates body & steps away from AP -> net positive RSSI drop
            doppler_hz = speed_mps[mask] / WAVELENGTH_M
            phase_acc = np.cumsum(2.0 * math.pi * doppler_hz * dt)
            base_walk_drop = rng.uniform(3.2, 7.5)
            extra_fade_db[mask] += np.maximum(
                0.0,
                base_walk_drop + 2.8 * np.sin(phase_acc + rng.uniform(0.0, 2.0 * math.pi)) + 1.4 * np.sin(0.9 * t[mask]),
            )

    def _inject_desk_bumps() -> None:
        nonlocal ax, ay, az, gx, gy, gz
        n_bumps = int(rng.integers(2, 5))
        for _ in range(n_bumps):
            if n <= lead_in_ticks + 12:
                break
            b_start = int(rng.integers(lead_in_ticks, n - 10))
            b_len = int(rng.integers(4, 12))
            b_end = min(n, b_start + b_len)
            sl = slice(b_start, b_end)
            # Keep accel_var realistic (<= 0.008 g^2) and gyro 2-10 dps (hard negative!)
            ax[sl] += rng.normal(0.0, rng.uniform(0.03, 0.055), size=b_end - b_start)
            ay[sl] += rng.normal(0.0, rng.uniform(0.03, 0.055), size=b_end - b_start)
            az[sl] += rng.normal(0.0, rng.uniform(0.03, 0.06), size=b_end - b_start)
            g_amp = rng.uniform(3.8, 10.5)
            gx[sl] += rng.normal(0.0, g_amp, size=b_end - b_start)
            gy[sl] += rng.normal(0.0, g_amp, size=b_end - b_start)
            gz[sl] += rng.normal(0.0, g_amp * 0.7, size=b_end - b_start)

    def _inject_benign_pir_pulses(prob_count: int = 2) -> None:
        for _ in range(prob_count):
            if n <= lead_in_ticks + 15:
                break
            p_start = int(rng.integers(lead_in_ticks, n - 12))
            p_len = int(rng.integers(10, 40))  # 1.0 - 4.0 s benign motion NOT blocking LoS
            pir_state[p_start : min(n, p_start + p_len)] = 1

    # 2. Populate variant-specific multimodal physics after quiet lead-in
    if variant == "normal_clean":
        # Occasional 1-tick PIR bounce + gentle ambient RF drift
        if rng.random() < 0.45 and n > lead_in_ticks + 20:
            bounce_idx = rng.integers(lead_in_ticks, n - 2, size=int(rng.integers(1, 3)))
            pir_state[bounce_idx] = 1
        extra_fade_db[active] += np.maximum(0.0, rng.normal(0.4, 0.9, size=int(active.sum())))

    elif variant == "benign_pir":
        # Hard Negative 1: PIR=1 for 1-4 s WITHOUT blocking AP line-of-sight
        _inject_benign_pir_pulses(prob_count=int(rng.integers(2, 4)))
        # Mild ambient 0.5-2.0 dB room flutter so RF stays clearly benign
        extra_fade_db[active] += np.maximum(0.0, rng.normal(0.5, 0.7, size=int(active.sum())))

    elif variant == "desk_bump":
        # Hard Negative 2: resting desk-bump micro-vibrations (gyro 2-10 dps, accel_var <= 0.008)
        _inject_desk_bumps()
        if rng.random() < 0.30:
            _inject_benign_pir_pulses(prob_count=1)

    elif variant == "mobility_standard":
        labels[active] = LABEL_DEVICE_MOBILITY
        _inject_motion(active, body_fade=True)
        # Occasional unrelated person walking nearby during mobility
        if rng.random() < 0.25:
            _inject_benign_pir_pulses(prob_count=1)

    elif variant == "shadowing_standard":
        hold_s = float(np.clip(config.pir_hold_s, 2.2, 4.0))
        depth_db = float(np.clip(config.shadow_depth_db, 6.5, 15.0))
        span_start = config.lead_in_s + 0.8
        span_end = max(span_start + 1.5, config.duration_s - 2.0)
        n_cross = 3 if config.duration_s >= 16.0 else 2
        centers = np.linspace(span_start + 1.2, span_end - 1.2, n_cross) + rng.uniform(-0.4, 0.4, size=n_cross)
        for tc in centers:
            sigma_s = rng.uniform(0.55, 0.95)
            pulse_loss = depth_db * np.exp(-0.5 * ((t - tc) / sigma_s) ** 2)
            shadow_loss_db += pulse_loss
            pir_start = max(config.lead_in_s, tc - rng.uniform(0.25, 0.55))
            pir_end = min(config.duration_s, pir_start + hold_s)
            win = (t >= pir_start) & (t <= pir_end)
            pir_state[win] = 1
            # Mark active crossing + PIR hold as Human_Shadowing (2); quiet gaps stay Normal_Static (0)
            labels[win | ((t >= config.lead_in_s) & (pulse_loss >= 2.0))] = LABEL_HUMAN_SHADOWING
        if rng.random() < 0.25:
            _inject_desk_bumps()

    elif variant in {"jamming_standard", "jamming_pir_evasion", "jamming_mobility_compound", "jamming_low_jsr_stealth"}:
        eff_jsr = float(config.jsr_db)
        if variant == "jamming_low_jsr_stealth":
            eff_jsr = float(rng.uniform(-3.0, 4.0))
            eff_jtype = str(rng.choice(["periodic", "reactive", "sweeping"]))
        elif variant == "jamming_mobility_compound":
            # Guarantee physics-aware mobility override signature (noise_rise >= 12 dB)
            eff_jsr = max(eff_jsr, float(rng.uniform(4.0, 14.0)))
            eff_jtype = str(rng.choice(["constant", "reactive", "periodic"]))
        else:
            eff_jtype = config.jammer_type if config.jammer_type != "none" else "constant"

        jam_cfg = IndoorRoomConfig(
            **{
                **dataclasses.asdict(config),
                "label": LABEL_CONFIRMED_JAMMING,
                "jammer_type": eff_jtype,
                "jsr_db": eff_jsr,
                "scenario_variant": "pure",
            }
        )
        tx_act = np.where(rng.random(n) < 0.85, 1.0, 0.40) if eff_jtype == "reactive" else (rng.random(n) < 0.78).astype(np.float64)
        nf_all, jf_all = _compute_jammer_interference_db(
            jam_cfg, t - config.lead_in_s, config.baseline_rssi_dbm, config.noise_floor_dbm, tx_act
        )
        # Apply jamming strictly after the quiet 3.0 s lead-in
        noise_floor_dbm[active] = nf_all[active]
        jammer_factor[active] = jf_all[active]
        labels[active] = LABEL_CONFIRMED_JAMMING
        jammer_types[active] = eff_jtype
        jsr_arr[active] = eff_jsr

        # Make jamming RSSI also fluctuate realistically (mild negative fade when overwhelmed)
        extra_fade_db[active] += np.maximum(0.0, rng.normal(1.2, 1.1, size=int(active.sum())))

        if variant == "jamming_pir_evasion":
            # Compound Attack A: attacker jams continuously/intermittently while PIR=1 (> 4.5 s)
            evasion_start = lead_in_ticks + int(rng.integers(0, 8))
            evasion_len = int(rng.integers(60, max(65, n - evasion_start)))  # 6.0 s+ continuous PIR
            pir_state[evasion_start : min(n, evasion_start + evasion_len)] = 1
        elif variant == "jamming_mobility_compound":
            # Compound Attack B: simultaneous high IMU motion + active broadband jamming
            _inject_motion(active, body_fade=True)
            if rng.random() < 0.30:
                _inject_benign_pir_pulses(prob_count=1)
        elif variant == "jamming_low_jsr_stealth":
            # Borderline stealth jamming occasionally coincides with benign desk bump or PIR
            if rng.random() < 0.35:
                _inject_benign_pir_pulses(prob_count=1)
            if rng.random() < 0.35:
                _inject_desk_bumps()
        else:
            # Occasional realistic 1-tick PIR bounce or resting tremor
            if rng.random() < 0.25 and n > lead_in_ticks + 10:
                pir_state[int(rng.integers(lead_in_ticks, n - 2))] = 1
    else:
        raise ValueError(f"Unknown scenario_variant: {variant}")

    # Occasional realistic 1-tick PIR electrical bounce (never in lead-in)
    if variant not in {"shadowing_standard", "jamming_pir_evasion"} and rng.random() < 0.20:
        b_idx = int(rng.integers(lead_in_ticks, max(lead_in_ticks + 1, n - 1)))
        pir_state[b_idx] = 1

    accel_mag_g = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_rms_dps = np.sqrt((gx**2 + gy**2 + gz**2) / 3.0)
    imu_accel_var = (
        pd.Series(accel_mag_g)
        .rolling(window=WINDOW_SAMPLES, min_periods=1)
        .var(ddof=0)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    pir_active_duration_s = compute_pir_active_duration(pir_state, dt_s=dt)

    # 3. 2.412 GHz RF multipath channel (Sionna RT anchor + 7-ray trajectory fading)
    active_solver = solver or SionnaIndoorSceneSolver(prefer_sionna=(config.engine != "analytic"))
    anchor_gain_db = active_solver.compute_anchor_path_gain_db(config)
    traj_gain_db = compute_analytic_room_path_gain_db(
        config, rx_pos, blocker_active=np.clip(shadow_loss_db, 0.0, 18.0)
    )
    relative_channel_db = traj_gain_db - traj_gain_db[0]
    anchor_bias_db = float(np.clip((anchor_gain_db - traj_gain_db[0]) * 0.1, -2.5, 2.5))

    # Realistic 1-2 dB ambient RF fluctuation on every scenario
    rf_noise_std = max(1.0, float(config.rssi_noise_std_db))
    rssi_dbm = (
        config.baseline_rssi_dbm
        + anchor_bias_db
        + relative_channel_db
        - extra_fade_db
        + rng.normal(0.0, rf_noise_std, size=n)
    )
    rssi_dbm = np.clip(rssi_dbm, -108.0, -25.0)
    noise_floor_dbm = noise_floor_dbm + rng.normal(0.0, 0.6, size=n)

    # 4. Derived sliding-window RF & MAC features
    rf = compute_rolling_rf_features(
        rssi_dbm=rssi_dbm,
        noise_floor_dbm=noise_floor_dbm,
        baseline_rssi_dbm=config.baseline_rssi_dbm,
        window=WINDOW_SAMPLES,
    )
    retry_rate, pdr, jitter_ms = _snr_to_mac_metrics(rf["snr_db"], jammer_factor, rng)
    if variant == "jamming_mobility_compound":
        # Physically distinguish broadband active jamming during motion (retry >= 0.45)
        retry_rate[active] = np.clip(np.maximum(retry_rate[active], 0.50 + rng.normal(0.18, 0.08, size=int(active.sum()))), 0.45, 0.99)
        pdr[active] = np.clip(np.minimum(pdr[active], 1.0 - retry_rate[active] + 0.04), 0.02, 0.60)

    df = pd.DataFrame(
        {
            "rssi_dbm": np.round(rf["rssi_dbm"], 4),
            "delta_rssi_db": np.round(rf["delta_rssi_db"], 4),
            "rssi_rolling_std": np.round(rf["rssi_rolling_std"], 4),
            "noise_floor_dbm": np.round(rf["noise_floor_dbm"], 4),
            "snr_db": np.round(rf["snr_db"], 4),
            "packet_retry_rate": np.round(retry_rate, 4),
            "pdr": np.round(pdr, 4),
            "jitter_ms": np.round(jitter_ms, 4),
            "imu_accel_mag_g": np.round(accel_mag_g, 5),
            "imu_accel_var": np.round(imu_accel_var, 6),
            "imu_gyro_rms_dps": np.round(gyro_rms_dps, 4),
            "pir_state": pir_state.astype(np.int64),
            "pir_active_duration_s": np.round(pir_active_duration_s, 4),
            "timestamp_s": t,
            "scenario_id": config.scenario_id,
            "jammer_type": jammer_types,
            "jsr_db": np.round(jsr_arr, 3),
            "label": labels,
        }
    )
    return df[UNIFIED_SCHEMA_COLUMNS]


def simulate_scenario(
    config: IndoorRoomConfig,
    solver: Optional[SionnaIndoorSceneSolver] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate a single synchronized 10 Hz multimodal scenario conforming to unified schema."""
    rng = np.random.default_rng(seed)
    if config.scenario_variant != "pure":
        return _simulate_multistate_scenario(config, solver=solver, rng=rng)
    dt = 1.0 / config.sample_rate_hz
    n = int(round(config.duration_s * config.sample_rate_hz))
    t = np.round(np.arange(n, dtype=np.float64) * dt, 4)

    # 1. Coupled kinematics + MPU6050 readings
    rx_pos, speed_mps, accel_mag_g, gyro_rms_dps = _generate_rx_kinematics(config, t, rng)

    # Compute rolling 1-second (10-sample) acceleration variance
    imu_accel_var = (
        pd.Series(accel_mag_g)
        .rolling(window=WINDOW_SAMPLES, min_periods=1)
        .var(ddof=0)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )

    # 2. Coupled dielectric human-body shadowing + HC-SR501 PIR pulse
    shadow_loss_db, pir_state, pir_active_duration_s = _generate_human_shadowing_and_pir(
        config, t, rng
    )

    # 3. 2.412 GHz RF multipath channel (anchor via Sionna RT when enabled + trajectory fading)
    active_solver = solver or SionnaIndoorSceneSolver(prefer_sionna=(config.engine != "analytic"))
    anchor_gain_db = active_solver.compute_anchor_path_gain_db(config)
    traj_gain_db = compute_analytic_room_path_gain_db(
        config, rx_pos, blocker_active=shadow_loss_db
    )
    # Normalize trajectory gain relative to static anchor so baseline_rssi_dbm controls room offset
    relative_channel_db = traj_gain_db - traj_gain_db[0]

    # Add realistic indoor micro-Doppler / receiver front-end noise + Sionna anchor delta
    if config.label == LABEL_DEVICE_MOBILITY:
        # Phase-coherent fading ripples corresponding to v / lambda (half-wavelength ~6.22 cm)
        doppler_hz = speed_mps / WAVELENGTH_M
        phase_acc = np.cumsum(2.0 * math.pi * doppler_hz * dt)
        doppler_ripple_db = 2.8 * np.sin(phase_acc + rng.uniform(0.0, 2.0 * math.pi))
        # Subtle shadow fading drift as RX moves around furniture
        slow_fade_db = 1.6 * np.sin(0.9 * t + rng.uniform(0.0, 2.0 * math.pi))
    else:
        doppler_ripple_db = np.zeros(n, dtype=np.float64)
        slow_fade_db = np.zeros(n, dtype=np.float64)

    # Tiny anchor offset regularization (keeps baseline room RSSI inside [-72, -45] dBm)
    anchor_bias_db = float(np.clip((anchor_gain_db - traj_gain_db[0]) * 0.1, -2.5, 2.5))
    rssi_dbm = (
        config.baseline_rssi_dbm
        + anchor_bias_db
        + relative_channel_db
        + doppler_ripple_db
        + slow_fade_db
        + rng.normal(0.0, config.rssi_noise_std_db, size=n)
    )
    rssi_dbm = np.clip(rssi_dbm, -108.0, -25.0)

    # 4. Legal mathematical jamming models
    # Realistic bursty 802.11 packet activity mask for reactive jammer
    tx_activity_mask = (rng.random(n) < 0.72).astype(np.float64)
    # Guarantee reactive jamming stays strongly observable during jamming episodes
    if config.jammer_type == "reactive":
        tx_activity_mask = np.where(rng.random(n) < 0.82, 1.0, 0.35)

    noise_floor_dbm, jammer_factor = _compute_jammer_interference_db(
        config,
        t,
        baseline_rssi_dbm=config.baseline_rssi_dbm,
        noise_floor_dbm=config.noise_floor_dbm,
        tx_activity_mask=tx_activity_mask,
    )
    # Constant/periodic/sweeping jamming can raise apparent received energy slightly at RSSI detector
    rssi_dbm = rssi_dbm + rng.normal(0.0, 0.35, size=n) * jammer_factor

    # 5. Derived sliding-window RF features
    rf = compute_rolling_rf_features(
        rssi_dbm=rssi_dbm,
        noise_floor_dbm=noise_floor_dbm,
        baseline_rssi_dbm=config.baseline_rssi_dbm,
        window=WINDOW_SAMPLES,
    )
    retry_rate, pdr, jitter_ms = _snr_to_mac_metrics(rf["snr_db"], jammer_factor, rng)

    df = pd.DataFrame(
        {
            "rssi_dbm": np.round(rf["rssi_dbm"], 4),
            "delta_rssi_db": np.round(rf["delta_rssi_db"], 4),
            "rssi_rolling_std": np.round(rf["rssi_rolling_std"], 4),
            "noise_floor_dbm": np.round(rf["noise_floor_dbm"], 4),
            "snr_db": np.round(rf["snr_db"], 4),
            "packet_retry_rate": np.round(retry_rate, 4),
            "pdr": np.round(pdr, 4),
            "jitter_ms": np.round(jitter_ms, 4),
            "imu_accel_mag_g": np.round(accel_mag_g, 5),
            "imu_accel_var": np.round(imu_accel_var, 6),
            "imu_gyro_rms_dps": np.round(gyro_rms_dps, 4),
            "pir_state": pir_state.astype(np.int64),
            "pir_active_duration_s": np.round(pir_active_duration_s, 4),
            "timestamp_s": t,
            "scenario_id": config.scenario_id,
            "jammer_type": config.jammer_type if config.label == LABEL_CONFIRMED_JAMMING else "none",
            "jsr_db": float(config.jsr_db) if config.label == LABEL_CONFIRMED_JAMMING else 0.0,
            "label": int(config.label),
        }
    )

    return df[UNIFIED_SCHEMA_COLUMNS]


def build_smoke_scenario(
    label: int = LABEL_DEVICE_MOBILITY,
    jammer_type: str = "none",
    engine: Literal["auto", "sionna", "analytic"] = "auto",
) -> pd.DataFrame:
    """Convenience helper to simulate a single 10 s scenario for verification."""
    cfg = IndoorRoomConfig(
        scenario_id=f"smoke_{label}_{jammer_type}",
        label=label,
        jammer_type=jammer_type,
        jsr_db=6.0 if label == LABEL_CONFIRMED_JAMMING else 0.0,
        engine=engine,
    )
    return simulate_scenario(cfg, seed=123)
