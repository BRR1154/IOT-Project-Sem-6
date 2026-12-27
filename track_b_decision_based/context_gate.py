"""Stage-2 Deterministic Physical-Context Gating Engine for Track B (Two-Stage Hybrid).

Fuses calibrated Stage-1 `rf_anomaly_prob` with live Raspberry Pi 3 sensors:
    - MPU6050 6-axis IMU (I2C Bus 1, 0x69, AD0 HIGH)
    - HC-SR501 PIR sensor (BCM GPIO 17)
    - DS3231 RTC (I2C Bus 1, 0x68) + AT24C32 EEPROM (I2C Bus 1, 0x57)
    - Built-in 2.4 GHz Wi-Fi `wlan0` (Ch 1 -> Ch 11 defensive hop)

Decision rules (exact specification):
    1. If `rf_anomaly_prob < T_rf` -> `Normal_Static` (0)
    2. Else if `imu_moving == True` -> `Device_Mobility` (1)  [Suppress Alert]
    3. Else if `pir_active == True` AND `anomaly_duration_s <= 4.5`
       -> `Human_Shadowing` (2)  [Suppress Alert]
    4. Else (both IMU & PIR quiet for >= 1.5 s, OR anomaly persists > 4.5 s timeout
       so an attacker cannot hide behind a walking person)
       -> `Confirmed_Jamming` (3) -> trigger `channel_hop(1 -> 11)` + write
          16-byte timestamped forensic struct to AT24C32 EEPROM.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from common.hardware import (
    BACKUP_CHANNEL,
    EdgeHAL,
    ForensicEvent,
    PRIMARY_CHANNEL,
)
from common.schema import (
    CLASS_ID_TO_NAME,
    IMU_MOVING_ACCEL_VAR_MIN,
    IMU_MOVING_GYRO_RMS_MIN,
    LABEL_CONFIRMED_JAMMING,
    LABEL_DEVICE_MOBILITY,
    LABEL_HUMAN_SHADOWING,
    LABEL_NORMAL_STATIC,
    PIR_HOLD_MAX_S,
    PIR_QUIET_CONFIRM_S,
    SAMPLE_PERIOD_S,
)


@dataclasses.dataclass
class ContextGateConfig:
    """Configurable thresholds for the Stage-2 deterministic context gate."""

    rf_prob_threshold: float = 0.50
    imu_accel_var_threshold: float = IMU_MOVING_ACCEL_VAR_MIN
    imu_gyro_rms_threshold: float = IMU_MOVING_GYRO_RMS_MIN
    pir_timeout_s: float = PIR_HOLD_MAX_S  # 4.5 s anti-evasion timeout
    quiet_confirm_s: float = PIR_QUIET_CONFIRM_S  # 1.5 s quiet hysteresis
    hop_cooldown_s: float = 10.0  # minimum gap between consecutive channel hops/logs
    primary_channel: int = PRIMARY_CHANNEL
    backup_channel: int = BACKUP_CHANNEL


@dataclasses.dataclass(frozen=True)
class GateDecision:
    """Output emitted at each 10 Hz tick by `ContextGateEngine.update`."""

    label: int
    label_name: str
    suppressed: bool
    reason: str
    rf_anomaly_prob: float
    anomaly_duration_s: float
    quiet_duration_s: float
    imu_moving: bool
    pir_active: bool
    pir_timeout_override: bool
    triggered_mitigation: bool
    eeprom_offset: Optional[int] = None
    channel_hop_ok: Optional[bool] = None


class ContextGateEngine:
    """Stateful deterministic Stage-2 context gate enforcing anti-evasion PIR timeout."""

    def __init__(
        self,
        config: Optional[ContextGateConfig] = None,
        hal: Optional[EdgeHAL] = None,
    ) -> None:
        self.config = config or ContextGateConfig()
        self.hal = hal
        self.reset()

    def reset(self) -> None:
        self._last_timestamp_s: Optional[float] = None
        self._anomaly_start_s: Optional[float] = None
        self._quiet_elapsed_s: float = 0.0
        self._last_context_label: int = LABEL_NORMAL_STATIC
        self._last_mitigation_s: float = -1e9
        self.current_channel: int = self.config.primary_channel

    def update(
        self,
        timestamp_s: float,
        rf_anomaly_prob: float,
        imu_accel_var: float,
        imu_gyro_rms_dps: float,
        pir_state: int,
        rssi_dbm: float = -65.0,
        snr_db: float = 20.0,
        packet_retry_rate: float = 0.0,
    ) -> GateDecision:
        """Process one synchronized 100 ms sensor window and return gating decision."""
        cfg = self.config
        if self._last_timestamp_s is None:
            dt = SAMPLE_PERIOD_S
        else:
            dt = max(0.0, float(timestamp_s) - self._last_timestamp_s)
        self._last_timestamp_s = float(timestamp_s)

        imu_moving = (
            imu_accel_var >= cfg.imu_accel_var_threshold
            or imu_gyro_rms_dps >= cfg.imu_gyro_rms_threshold
        )
        pir_active = int(pir_state) == 1

        # Track quiet duration across both physical sensors (resets on any motion/PIR)
        if imu_moving or pir_active:
            self._quiet_elapsed_s = 0.0
            self._last_context_label = (
                LABEL_DEVICE_MOBILITY if imu_moving else LABEL_HUMAN_SHADOWING
            )
        else:
            self._quiet_elapsed_s += dt

        # Rule 1: Below RF anomaly threshold -> Normal_Static
        if rf_anomaly_prob < cfg.rf_prob_threshold:
            self._anomaly_start_s = None
            return GateDecision(
                label=LABEL_NORMAL_STATIC,
                label_name=CLASS_ID_TO_NAME[LABEL_NORMAL_STATIC],
                suppressed=False,
                reason="rf_normal",
                rf_anomaly_prob=float(rf_anomaly_prob),
                anomaly_duration_s=0.0,
                quiet_duration_s=self._quiet_elapsed_s,
                imu_moving=imu_moving,
                pir_active=pir_active,
                pir_timeout_override=False,
                triggered_mitigation=False,
            )

        # RF anomaly is active: maintain continuous anomaly timer
        if self._anomaly_start_s is None:
            self._anomaly_start_s = float(timestamp_s)
        anomaly_dur = max(0.0, float(timestamp_s) - self._anomaly_start_s)

        # Rule 2: Physical device motion -> suppress as Device_Mobility
        if imu_moving:
            return GateDecision(
                label=LABEL_DEVICE_MOBILITY,
                label_name=CLASS_ID_TO_NAME[LABEL_DEVICE_MOBILITY],
                suppressed=True,
                reason="imu_moving_suppressed",
                rf_anomaly_prob=float(rf_anomaly_prob),
                anomaly_duration_s=anomaly_dur,
                quiet_duration_s=0.0,
                imu_moving=True,
                pir_active=pir_active,
                pir_timeout_override=False,
                triggered_mitigation=False,
            )

        # Rule 3: Active PIR within 4.5 s timeout -> suppress as Human_Shadowing
        if pir_active and anomaly_dur <= cfg.pir_timeout_s:
            return GateDecision(
                label=LABEL_HUMAN_SHADOWING,
                label_name=CLASS_ID_TO_NAME[LABEL_HUMAN_SHADOWING],
                suppressed=True,
                reason="pir_shadowing_suppressed",
                rf_anomaly_prob=float(rf_anomaly_prob),
                anomaly_duration_s=anomaly_dur,
                quiet_duration_s=0.0,
                imu_moving=False,
                pir_active=True,
                pir_timeout_override=False,
                triggered_mitigation=False,
            )

        # Rule 4a: Anti-evasion timeout override when anomaly persists > 4.5 s with PIR active
        pir_timeout_override = pir_active and (anomaly_dur > cfg.pir_timeout_s)

        # Rule 4b: Both sensors quiet for >= 1.5 s OR timeout override -> Confirmed_Jamming
        if pir_timeout_override or (self._quiet_elapsed_s >= cfg.quiet_confirm_s):
            reason = (
                "confirmed_jamming_pir_timeout_override"
                if pir_timeout_override
                else "confirmed_jamming_quiet_verified"
            )
            triggered = False
            eeprom_offset: Optional[int] = None
            hop_ok: Optional[bool] = None

            if (timestamp_s - self._last_mitigation_s) >= cfg.hop_cooldown_s:
                self._last_mitigation_s = float(timestamp_s)
                triggered = True
                old_ch = self.current_channel
                new_ch = cfg.backup_channel if old_ch != cfg.backup_channel else cfg.primary_channel
                if self.hal is not None:
                    hop_ok = self.hal.channel_hop(target_channel=new_ch)
                    if hop_ok:
                        self.current_channel = new_ch
                    event = ForensicEvent(
                        timestamp_unix=self.hal.read_rtc_unix(),
                        event_code=LABEL_CONFIRMED_JAMMING,
                        old_channel=old_ch,
                        new_channel=new_ch,
                        rssi_dbm=float(rssi_dbm),
                        snr_db=float(snr_db),
                        packet_retry_rate=float(packet_retry_rate),
                        rf_anomaly_prob=float(rf_anomaly_prob),
                        pir_active=pir_active,
                        imu_moving=False,
                        pir_timeout_override=pir_timeout_override,
                        channel_hop_ok=bool(hop_ok),
                    )
                    eeprom_offset = self.hal.write_eeprom_record(event)
                else:
                    self.current_channel = new_ch
                    hop_ok = True

            return GateDecision(
                label=LABEL_CONFIRMED_JAMMING,
                label_name=CLASS_ID_TO_NAME[LABEL_CONFIRMED_JAMMING],
                suppressed=False,
                reason=reason,
                rf_anomaly_prob=float(rf_anomaly_prob),
                anomaly_duration_s=anomaly_dur,
                quiet_duration_s=self._quiet_elapsed_s,
                imu_moving=False,
                pir_active=pir_active,
                pir_timeout_override=pir_timeout_override,
                triggered_mitigation=triggered,
                eeprom_offset=eeprom_offset,
                channel_hop_ok=hop_ok,
            )

        # Hysteresis hold: sensors just returned quiet (< 1.5 s ago)
        hold_label = (
            self._last_context_label
            if self._last_context_label in (LABEL_DEVICE_MOBILITY, LABEL_HUMAN_SHADOWING)
            else LABEL_HUMAN_SHADOWING
        )
        return GateDecision(
            label=hold_label,
            label_name=CLASS_ID_TO_NAME[hold_label],
            suppressed=True,
            reason="quiet_hysteresis_hold",
            rf_anomaly_prob=float(rf_anomaly_prob),
            anomaly_duration_s=anomaly_dur,
            quiet_duration_s=self._quiet_elapsed_s,
            imu_moving=False,
            pir_active=False,
            pir_timeout_override=False,
            triggered_mitigation=False,
        )
