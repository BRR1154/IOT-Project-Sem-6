"""Stage-2 Deterministic Physics-Aware Physical-Context Gating Engine (Track B).

Fuses calibrated Stage-1 `rf_anomaly_prob` with live Raspberry Pi 3 / ESP32 sensors:
    - MPU6050 6-axis IMU (I2C 0x69, AD0 HIGH)
    - HC-SR501 PIR sensor (GPIO 17 on Pi 3 / GPIO 27 on ESP32)
    - DS3231 RTC (I2C 0x68) + hash-chained AT24C32 EEPROM (I2C 0x57)
    - Adaptive Ch 1 / 6 / 11 failover via `nmcli` / `iw` (or ESP32 `esp_wifi_set_channel`)

Decision rules (exact specification):
    1. If `rf_anomaly_prob < T_rf` -> `Normal_Static` (0)
    2. Else if `imu_moving == True`:
       - **Physics-Aware Mobility Override:** If `noise_rise_db >= 12.0` AND
         `packet_retry_rate >= 0.45`, broadband/active jamming is physically
         distinguishable from multipath fading during motion -> confirm
         `Confirmed_Jamming` (3) with `MOBILITY_OVERRIDE` flag!
       - Otherwise -> `Device_Mobility` (1) [Suppress Alert]
    3. Else if `pir_active == True` AND `anomaly_duration_s <= 4.5`
       -> `Human_Shadowing` (2) [Suppress Alert]
    4. Else (both IMU & PIR quiet for >= 1.5 s, OR anomaly persists > 4.5 s timeout
       so an attacker cannot hide behind a walking person)
       -> `Confirmed_Jamming` (3) -> adaptive channel failover (`Ch 1/6/11`) +
          16-byte SHA-256 hash-chained record in AT24C32 EEPROM.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from common.hardware import (
    BACKUP_CHANNEL,
    EVENT_CONFIRMED_JAMMING,
    EdgeHAL,
    ForensicEvent,
    JAMMER_NAME_TO_CODE,
    JAMMER_NONE,
    PRIMARY_CHANNEL,
    build_flags,
    select_best_channel,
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

# Physics-aware mobility override thresholds (jamming while device moves)
MOBILITY_OVERRIDE_NOISE_RISE_DB: float = 12.0
MOBILITY_OVERRIDE_RETRY_RATE: float = 0.45


@dataclasses.dataclass
class ContextGateConfig:
    """Configurable thresholds for the Stage-2 physics-aware context gate."""

    rf_prob_threshold: float = 0.50
    imu_accel_var_threshold: float = IMU_MOVING_ACCEL_VAR_MIN
    imu_gyro_rms_threshold: float = IMU_MOVING_GYRO_RMS_MIN
    mobility_override_noise_rise_db: float = MOBILITY_OVERRIDE_NOISE_RISE_DB
    mobility_override_retry_rate: float = MOBILITY_OVERRIDE_RETRY_RATE
    pir_timeout_s: float = PIR_HOLD_MAX_S  # 4.5 s anti-evasion timeout
    quiet_confirm_s: float = PIR_QUIET_CONFIRM_S  # 1.5 s quiet hysteresis
    hop_cooldown_s: float = 10.0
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
    mobility_override: bool
    sensor_degraded: bool
    triggered_mitigation: bool
    ch_after: int
    eeprom_offset: Optional[int] = None
    channel_hop_ok: Optional[bool] = None


class ContextGateEngine:
    """Stateful Stage-2 context gate with mobility override and PIR anti-evasion timeout."""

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

    def _trigger_mitigation(
        self,
        *,
        timestamp_s: float,
        snr_drop_db: float,
        jammer_type_name: str,
        pir_active: bool,
        pir_timeout_override: bool,
        mobility_override: bool,
        esp32_csi_active: bool,
        sensor_degraded: bool,
        ch_scores: Optional[dict[int, float]],
    ) -> tuple[bool, int, Optional[int], Optional[bool]]:
        cfg = self.config
        if (timestamp_s - self._last_mitigation_s) < cfg.hop_cooldown_s:
            return False, self.current_channel, None, None

        self._last_mitigation_s = float(timestamp_s)
        old_ch = self.current_channel
        new_ch = select_best_channel(old_ch, ch_scores=ch_scores)
        eeprom_offset: Optional[int] = None
        hop_ok: Optional[bool] = None

        if self.hal is not None:
            hop_ok = self.hal.channel_hop(target_channel=new_ch, ch_scores=ch_scores)
            if hop_ok:
                self.current_channel = new_ch
            snr_drop_x2 = int(max(0, min(255, round(max(0.0, snr_drop_db) * 2.0))))
            jcode = JAMMER_NAME_TO_CODE.get(str(jammer_type_name).lower(), JAMMER_NONE)
            flags = build_flags(
                pir_timeout=pir_timeout_override,
                mobility_override=mobility_override,
                esp32_csi_active=esp32_csi_active,
                sensor_degraded=sensor_degraded,
                pir_active=pir_active,
                channel_hop_ok=bool(hop_ok),
            )
            event = ForensicEvent(
                rtc_epoch=self.hal.read_rtc_unix(),
                event_code=EVENT_CONFIRMED_JAMMING,
                jammer_type=jcode,
                ch_before=old_ch,
                ch_after=new_ch if hop_ok else old_ch,
                snr_drop_x2=snr_drop_x2,
                flags=flags,
                seq_lo=self.hal.next_seq_lo(),
            )
            eeprom_offset = self.hal.write_eeprom_record(event)
        else:
            self.current_channel = new_ch
            hop_ok = True

        return True, self.current_channel, eeprom_offset, hop_ok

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
        *,
        noise_rise_db: float = 0.0,
        snr_drop_db: float = 0.0,
        jammer_type: str = "none",
        ch_scores: Optional[dict[int, float]] = None,
        esp32_csi_active: bool = False,
        sensor_degraded: bool = False,
    ) -> GateDecision:
        """Process one synchronized 100 ms sensor window and return gating decision."""
        cfg = self.config
        dt = SAMPLE_PERIOD_S if self._last_timestamp_s is None else max(0.0, float(timestamp_s) - self._last_timestamp_s)
        self._last_timestamp_s = float(timestamp_s)

        imu_moving = (not sensor_degraded) and (
            imu_accel_var >= cfg.imu_accel_var_threshold
            or imu_gyro_rms_dps >= cfg.imu_gyro_rms_threshold
        )
        pir_active = (not sensor_degraded) and (int(pir_state) == 1)

        if imu_moving or pir_active:
            self._quiet_elapsed_s = 0.0
            self._last_context_label = (
                LABEL_DEVICE_MOBILITY if imu_moving else LABEL_HUMAN_SHADOWING
            )
        else:
            self._quiet_elapsed_s += dt

        # Rule 1: Below RF anomaly threshold -> reflect physical 4-class context cleanly
        # (never triggers mitigation, while accurately reporting mobility / human presence).
        if rf_anomaly_prob < cfg.rf_prob_threshold:
            self._anomaly_start_s = None
            if imu_moving:
                lbl, reason = LABEL_DEVICE_MOBILITY, "imu_moving_rf_normal"
            elif pir_active:
                lbl, reason = LABEL_HUMAN_SHADOWING, "pir_active_rf_normal"
            else:
                lbl, reason = LABEL_NORMAL_STATIC, "rf_normal"
            return GateDecision(
                label=lbl,
                label_name=CLASS_ID_TO_NAME[lbl],
                suppressed=False,
                reason=reason,
                rf_anomaly_prob=float(rf_anomaly_prob),
                anomaly_duration_s=0.0,
                quiet_duration_s=self._quiet_elapsed_s,
                imu_moving=imu_moving,
                pir_active=pir_active,
                pir_timeout_override=False,
                mobility_override=False,
                sensor_degraded=sensor_degraded,
                triggered_mitigation=False,
                ch_after=self.current_channel,
            )

        if self._anomaly_start_s is None:
            self._anomaly_start_s = float(timestamp_s)
        anomaly_dur = max(0.0, float(timestamp_s) - self._anomaly_start_s)

        # Rule 2: Device moving -> check Physics-Aware Mobility Override first!
        if imu_moving:
            if (
                noise_rise_db >= cfg.mobility_override_noise_rise_db
                and packet_retry_rate >= cfg.mobility_override_retry_rate
            ):
                triggered, ch_after, eeprom_off, hop_ok = self._trigger_mitigation(
                    timestamp_s=timestamp_s,
                    snr_drop_db=snr_drop_db if snr_drop_db > 0 else max(0.0, noise_rise_db),
                    jammer_type_name=jammer_type,
                    pir_active=pir_active,
                    pir_timeout_override=False,
                    mobility_override=True,
                    esp32_csi_active=esp32_csi_active,
                    sensor_degraded=sensor_degraded,
                    ch_scores=ch_scores,
                )
                return GateDecision(
                    label=LABEL_CONFIRMED_JAMMING,
                    label_name=CLASS_ID_TO_NAME[LABEL_CONFIRMED_JAMMING],
                    suppressed=False,
                    reason="confirmed_jamming_mobility_override",
                    rf_anomaly_prob=float(rf_anomaly_prob),
                    anomaly_duration_s=anomaly_dur,
                    quiet_duration_s=0.0,
                    imu_moving=True,
                    pir_active=pir_active,
                    pir_timeout_override=False,
                    mobility_override=True,
                    sensor_degraded=sensor_degraded,
                    triggered_mitigation=triggered,
                    ch_after=ch_after,
                    eeprom_offset=eeprom_off,
                    channel_hop_ok=hop_ok,
                )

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
                mobility_override=False,
                sensor_degraded=sensor_degraded,
                triggered_mitigation=False,
                ch_after=self.current_channel,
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
                mobility_override=False,
                sensor_degraded=sensor_degraded,
                triggered_mitigation=False,
                ch_after=self.current_channel,
            )

        # Rule 4: Anti-evasion PIR timeout (> 4.5 s), quiet verified (>= 1.5 s),
        # or SensorWatchdog RF-conservative degraded mode.
        pir_timeout_override = pir_active and (anomaly_dur > cfg.pir_timeout_s)
        if sensor_degraded or pir_timeout_override or (self._quiet_elapsed_s >= cfg.quiet_confirm_s):
            if pir_timeout_override:
                reason = "confirmed_jamming_pir_timeout_override"
            elif sensor_degraded:
                reason = "confirmed_jamming_sensor_degraded_rf_only"
            else:
                reason = "confirmed_jamming_quiet_verified"

            triggered, ch_after, eeprom_off, hop_ok = self._trigger_mitigation(
                timestamp_s=timestamp_s,
                snr_drop_db=snr_drop_db if snr_drop_db > 0 else max(0.0, noise_rise_db),
                jammer_type_name=jammer_type,
                pir_active=pir_active,
                pir_timeout_override=pir_timeout_override,
                mobility_override=False,
                esp32_csi_active=esp32_csi_active,
                sensor_degraded=sensor_degraded,
                ch_scores=ch_scores,
            )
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
                mobility_override=False,
                sensor_degraded=sensor_degraded,
                triggered_mitigation=triggered,
                ch_after=ch_after,
                eeprom_offset=eeprom_off,
                channel_hop_ok=hop_ok,
            )

        # Hysteresis hold (< 1.5 s after motion/PIR cleared)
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
            mobility_override=False,
            sensor_degraded=sensor_degraded,
            triggered_mitigation=False,
            ch_after=self.current_channel,
        )
