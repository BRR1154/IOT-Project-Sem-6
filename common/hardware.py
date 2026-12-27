"""Dual-mode hardware configuration, hash-chained AT24C32 EEPROM ledger, adaptive
station/AP channel failover, sensor-health watchdog, and HAL implementations.

Dual-Mode Hardware Contract (Team-14-AIM-B):
    - Mode 1 (Primary - Hybrid):
        Raspberry Pi 3 (Python 3, I2C sensors + ML fusion + nmcli failover)
        + ESP32 over USB serial (/dev/ttyUSB0 or /dev/ttyACM0, 921600 baud) as a
          passive 2.4 GHz Wi-Fi CSI + promiscuous 802.11 sniffer & Ch 1/6/11 probe.
    - Mode 2 (Fallback - Standalone ESP32):
        Single ESP32 reading the same 4 sensors on 3.3 V I2C/GPIO and running the
        exported pure-C TinyML model natively (`firmware/esp32_standalone/`).

Fixed Sensor Bus & Address Map:
    - MPU6050 6-Axis IMU: I2C 0x69 (AD0 pulled HIGH to avoid collision with DS3231)
    - DS3231 RTC:         I2C 0x68
    - AT24C32 EEPROM:     I2C 0x57 (32 B page, >= 5 ms t_WR, 16-bit [hi, lo] addr)
    - HC-SR501 PIR:       BCM GPIO 17 (Pi 3) / GPIO 27 (ESP32), 5 V VCC, 3.3 V OUT
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import struct
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# --- Canonical Hardware Bus & Pin Constants ---
WIFI_INTERFACE: str = "wlan0"
CANDIDATE_CHANNELS: tuple[int, ...] = (1, 6, 11)
PRIMARY_CHANNEL: int = 1
PRIMARY_FREQ_MHZ: int = 2412
MID_CHANNEL: int = 6
MID_FREQ_MHZ: int = 2437
BACKUP_CHANNEL: int = 11
BACKUP_FREQ_MHZ: int = 2462
CHANNEL_TO_FREQ_MHZ: dict[int, int] = {
    1: 2412,
    6: 2437,
    11: 2462,
}

I2C_BUS_ID: int = 1
MPU6050_I2C_ADDR: int = 0x69  # AD0 pulled HIGH
DS3231_I2C_ADDR: int = 0x68
AT24C32_I2C_ADDR: int = 0x57
AT24C32_CAPACITY_BYTES: int = 4096
AT24C32_PAGE_SIZE_BYTES: int = 32
AT24C32_WRITE_DELAY_S: float = 0.006  # 6 ms > 5 ms t_WR datasheet max

PIR_GPIO_BCM_PIN: int = 17      # Raspberry Pi 3 BCM pin
ESP32_PIR_GPIO_PIN: int = 27    # Standalone ESP32 GPIO pin
ESP32_I2C_SDA_PIN: int = 21
ESP32_I2C_SCL_PIN: int = 22
ESP32_SERIAL_BAUD: int = 921600

# --- Tamper-Evident Hash-Chained 16-Byte Forensic Record ---
# Identical to packed C struct on ESP32 (little-endian):
#   bytes 0..3   uint32 rtc_epoch     (DS3231 UTC epoch seconds)
#   byte  4      uint8  event_code    (0=BOOT, 1=CONFIRMED_JAMMING, 2=CHANNEL_HOP, 3=SENSOR_FAULT)
#   byte  5      uint8  jammer_type   (0=NONE, 1=CONSTANT, 2=PERIODIC, 3=REACTIVE, 4=SWEEPING)
#   byte  6      uint8  ch_before     (e.g., 1, 6, or 11)
#   byte  7      uint8  ch_after      (e.g., 1, 6, or 11)
#   byte  8      uint8  snr_drop_x2   (quantized 0..255, i.e. 0.5 dB resolution)
#   byte  9      uint8  flags         (bitmask below)
#   byte  10     uint8  seq_lo        (rolling 8-bit sequence counter)
#   byte  11     uint8  reserved      (always 0x00 for 12-byte SHA-256 input alignment)
#   bytes 12..15 char[4] chain_hash   (SHA256(prev_chain_hash_4B || record_first_12B)[:4])
FORENSIC_STRUCT_FMT: str = "<IBBBBBBBB4s"
FORENSIC_PAYLOAD_SIZE: int = 12
FORENSIC_HASH_SIZE: int = 4
FORENSIC_RECORD_SIZE: int = struct.calcsize(FORENSIC_STRUCT_FMT)
assert FORENSIC_RECORD_SIZE == 16, f"Expected 16-byte record, got {FORENSIC_RECORD_SIZE}"
MAX_FORENSIC_RECORDS: int = AT24C32_CAPACITY_BYTES // FORENSIC_RECORD_SIZE  # 256 records
GENESIS_CHAIN_HASH: bytes = b"\x00\x00\x00\x00"

# Event codes
EVENT_BOOT: int = 0
EVENT_CONFIRMED_JAMMING: int = 1
EVENT_CHANNEL_HOP: int = 2
EVENT_SENSOR_FAULT: int = 3

EVENT_CODE_NAMES: dict[int, str] = {
    EVENT_BOOT: "BOOT",
    EVENT_CONFIRMED_JAMMING: "CONFIRMED_JAMMING",
    EVENT_CHANNEL_HOP: "CHANNEL_HOP",
    EVENT_SENSOR_FAULT: "SENSOR_FAULT",
}

# Jammer type codes
JAMMER_NONE: int = 0
JAMMER_CONSTANT: int = 1
JAMMER_PERIODIC: int = 2
JAMMER_REACTIVE: int = 3
JAMMER_SWEEPING: int = 4

JAMMER_CODE_TO_NAME: dict[int, str] = {
    JAMMER_NONE: "none",
    JAMMER_CONSTANT: "constant",
    JAMMER_PERIODIC: "periodic",
    JAMMER_REACTIVE: "reactive",
    JAMMER_SWEEPING: "sweeping",
}
JAMMER_NAME_TO_CODE: dict[str, int] = {v: k for k, v in JAMMER_CODE_TO_NAME.items()}

# Flags bitmask
FLAG_PIR_TIMEOUT: int = 1 << 0
FLAG_MOBILITY_OVERRIDE: int = 1 << 1
FLAG_ESP32_CSI_ACTIVE: int = 1 << 2
FLAG_SENSOR_DEGRADED: int = 1 << 3
FLAG_PIR_ACTIVE: int = 1 << 4
FLAG_CHANNEL_HOP_OK: int = 1 << 5


def compute_chain_hash(prev_chain_hash: bytes, payload_12b: bytes) -> bytes:
    """Compute truncated SHA-256 chain hash: SHA256(prev_4B || payload_12B)[:4]."""
    if len(prev_chain_hash) != FORENSIC_HASH_SIZE:
        raise ValueError(f"prev_chain_hash must be {FORENSIC_HASH_SIZE} bytes")
    if len(payload_12b) != FORENSIC_PAYLOAD_SIZE:
        raise ValueError(f"payload_12b must be {FORENSIC_PAYLOAD_SIZE} bytes")
    return hashlib.sha256(prev_chain_hash + payload_12b).digest()[:FORENSIC_HASH_SIZE]


def split_at24c32_page_writes(
    offset: int,
    data: bytes,
    page_size: int = AT24C32_PAGE_SIZE_BYTES,
) -> list[tuple[int, bytes]]:
    """Split an arbitrary AT24C32 write into chunks that never cross 32-byte page boundaries."""
    if offset < 0 or offset + len(data) > AT24C32_CAPACITY_BYTES:
        raise ValueError(
            f"AT24C32 write range [{offset}, {offset + len(data)}) exceeds {AT24C32_CAPACITY_BYTES} B"
        )
    chunks: list[tuple[int, bytes]] = []
    cursor = offset
    pos = 0
    while pos < len(data):
        page_remaining = page_size - (cursor % page_size)
        take = min(page_remaining, len(data) - pos)
        chunks.append((cursor, data[pos : pos + take]))
        cursor += take
        pos += take
    return chunks


@dataclasses.dataclass(frozen=True)
class ForensicEvent:
    """Tamper-evident 16-byte hash-chained forensic record for AT24C32 EEPROM."""

    rtc_epoch: int
    event_code: int
    jammer_type: int = JAMMER_NONE
    ch_before: int = PRIMARY_CHANNEL
    ch_after: int = PRIMARY_CHANNEL
    snr_drop_x2: int = 0
    flags: int = 0
    seq_lo: int = 0
    reserved: int = 0
    chain_hash: bytes = GENESIS_CHAIN_HASH

    @property
    def pir_timeout_override(self) -> bool:
        return bool(self.flags & FLAG_PIR_TIMEOUT)

    @property
    def mobility_override(self) -> bool:
        return bool(self.flags & FLAG_MOBILITY_OVERRIDE)

    @property
    def esp32_csi_active(self) -> bool:
        return bool(self.flags & FLAG_ESP32_CSI_ACTIVE)

    @property
    def sensor_degraded(self) -> bool:
        return bool(self.flags & FLAG_SENSOR_DEGRADED)

    @property
    def pir_active(self) -> bool:
        return bool(self.flags & FLAG_PIR_ACTIVE)

    @property
    def channel_hop_ok(self) -> bool:
        return bool(self.flags & FLAG_CHANNEL_HOP_OK)

    @property
    def snr_drop_db(self) -> float:
        return self.snr_drop_x2 / 2.0

    def payload_bytes(self) -> bytes:
        """Pack the first 12 bytes (input to SHA-256 hash chain)."""
        return struct.pack(
            "<IBBBBBBBB",
            int(self.rtc_epoch) & 0xFFFFFFFF,
            int(self.event_code) & 0xFF,
            int(self.jammer_type) & 0xFF,
            int(self.ch_before) & 0xFF,
            int(self.ch_after) & 0xFF,
            int(max(0, min(255, self.snr_drop_x2))),
            int(self.flags) & 0xFF,
            int(self.seq_lo) & 0xFF,
            int(self.reserved) & 0xFF,
        )

    def with_chain_hash(self, prev_chain_hash: bytes = GENESIS_CHAIN_HASH) -> "ForensicEvent":
        """Return a copy with `chain_hash` computed from `prev_chain_hash`."""
        digest = compute_chain_hash(prev_chain_hash, self.payload_bytes())
        return dataclasses.replace(self, chain_hash=digest)

    def pack(self, prev_chain_hash: Optional[bytes] = None) -> bytes:
        """Pack record into exact 16 bytes; recomputes hash if `prev_chain_hash` is given."""
        payload = self.payload_bytes()
        h = (
            compute_chain_hash(prev_chain_hash, payload)
            if prev_chain_hash is not None
            else self.chain_hash
        )
        if len(h) != FORENSIC_HASH_SIZE:
            raise ValueError(f"chain_hash must be {FORENSIC_HASH_SIZE} bytes")
        return payload + h

    @classmethod
    def unpack(cls, raw: bytes) -> "ForensicEvent":
        """Unpack 16 raw bytes into a `ForensicEvent` (hash verified via `verify_eeprom_chain`)."""
        if len(raw) != FORENSIC_RECORD_SIZE:
            raise ValueError(f"Expected {FORENSIC_RECORD_SIZE} bytes, got {len(raw)}")
        (
            rtc_epoch,
            event_code,
            jammer_type,
            ch_before,
            ch_after,
            snr_drop_x2,
            flags,
            seq_lo,
            reserved,
            chain_hash,
        ) = struct.unpack(FORENSIC_STRUCT_FMT, raw)
        return cls(
            rtc_epoch=rtc_epoch,
            event_code=event_code,
            jammer_type=jammer_type,
            ch_before=ch_before,
            ch_after=ch_after,
            snr_drop_x2=snr_drop_x2,
            flags=flags,
            seq_lo=seq_lo,
            reserved=reserved,
            chain_hash=chain_hash,
        )


def verify_eeprom_chain(
    records: list[ForensicEvent],
    genesis_hash: bytes = GENESIS_CHAIN_HASH,
) -> tuple[bool, int]:
    """Verify the SHA-256 hash chain across sequential 16-byte forensic records.

    Returns:
        (True, -1) if the entire ledger chain is valid (including empty list).
        (False, bad_index) pointing to the first tampered or corrupted record.
    """
    prev_hash = genesis_hash
    for idx, rec in enumerate(records):
        expected = compute_chain_hash(prev_hash, rec.payload_bytes())
        if rec.chain_hash != expected:
            return False, idx
        prev_hash = rec.chain_hash
    return True, -1


def verify_raw_eeprom_dump(
    raw_bytes: bytes,
    genesis_hash: bytes = GENESIS_CHAIN_HASH,
) -> tuple[bool, int, list[ForensicEvent]]:
    """Decode sequential non-erased 16-byte records from an AT24C32 dump and verify chain."""
    records: list[ForensicEvent] = []
    empty_slot = b"\xFF" * FORENSIC_RECORD_SIZE
    for offset in range(0, len(raw_bytes) - (len(raw_bytes) % FORENSIC_RECORD_SIZE), FORENSIC_RECORD_SIZE):
        chunk = raw_bytes[offset : offset + FORENSIC_RECORD_SIZE]
        if chunk == empty_slot:
            break
        records.append(ForensicEvent.unpack(chunk))
    ok, bad_idx = verify_eeprom_chain(records, genesis_hash=genesis_hash)
    return ok, bad_idx, records


def build_flags(
    *,
    pir_timeout: bool = False,
    mobility_override: bool = False,
    esp32_csi_active: bool = False,
    sensor_degraded: bool = False,
    pir_active: bool = False,
    channel_hop_ok: bool = False,
) -> int:
    """Pack boolean event flags into the 1-byte forensic flags bitmask."""
    return (
        (FLAG_PIR_TIMEOUT if pir_timeout else 0)
        | (FLAG_MOBILITY_OVERRIDE if mobility_override else 0)
        | (FLAG_ESP32_CSI_ACTIVE if esp32_csi_active else 0)
        | (FLAG_SENSOR_DEGRADED if sensor_degraded else 0)
        | (FLAG_PIR_ACTIVE if pir_active else 0)
        | (FLAG_CHANNEL_HOP_OK if channel_hop_ok else 0)
    )


def select_best_channel(
    current_channel: int,
    ch_scores: Optional[dict[int, float]] = None,
    candidates: tuple[int, ...] = CANDIDATE_CHANNELS,
) -> int:
    """Choose the healthiest non-current channel from Ch 1 / 6 / 11."""
    alternatives = [ch for ch in candidates if ch != current_channel]
    if not alternatives:
        return current_channel
    if ch_scores:
        best = max(alternatives, key=lambda ch: float(ch_scores.get(ch, ch_scores.get(str(ch), -1.0))))
        if float(ch_scores.get(best, ch_scores.get(str(best), -1.0))) >= 0.0:
            return best
    # Deterministic fallback rotation: 1 -> 11, 6 -> 11, 11 -> 1
    if current_channel == 11:
        return 1
    return 11


def parse_iw_survey_channel_scores(survey_text: str) -> dict[int, float]:
    """Parse `iw dev wlan0 survey dump` output into 0..100 health scores for Ch 1/6/11."""
    freq_to_ch = {v: k for k, v in CHANNEL_TO_FREQ_MHZ.items()}
    scores: dict[int, float] = {}
    cur_freq: Optional[int] = None
    active_ms: Optional[float] = None
    busy_ms: Optional[float] = None
    noise_dbm: Optional[float] = None

    def _flush() -> None:
        if cur_freq in freq_to_ch:
            ch = freq_to_ch[cur_freq]
            busy_ratio = 0.0
            if active_ms and active_ms > 0 and busy_ms is not None:
                busy_ratio = max(0.0, min(1.0, busy_ms / active_ms))
            nf_penalty = 0.0
            if noise_dbm is not None:
                nf_penalty = max(0.0, min(40.0, (noise_dbm - (-95.0)) * 2.0))
            scores[ch] = round(max(0.0, min(100.0, 100.0 - 60.0 * busy_ratio - nf_penalty)), 2)

    for line in survey_text.splitlines():
        m_freq = re.search(r"frequency:\s*(\d+)\s*MHz", line)
        if m_freq:
            _flush()
            cur_freq = int(m_freq.group(1))
            active_ms = None
            busy_ms = None
            noise_dbm = None
            continue
        m_noise = re.search(r"noise:\s*(-?\d+(?:\.\d+)?)\s*dBm", line)
        if m_noise:
            noise_dbm = float(m_noise.group(1))
        m_active = re.search(r"channel active time:\s*(\d+)\s*ms", line)
        if m_active:
            active_ms = float(m_active.group(1))
        m_busy = re.search(r"channel busy time:\s*(\d+)\s*ms", line)
        if m_busy:
            busy_ms = float(m_busy.group(1))
    _flush()
    return scores


@dataclasses.dataclass(frozen=True)
class ImuSample:
    """Single MPU6050 6-axis reading converted to physical units."""

    accel_x_g: float
    accel_y_g: float
    accel_z_g: float
    gyro_x_dps: float
    gyro_y_dps: float
    gyro_z_dps: float

    @property
    def accel_mag_g(self) -> float:
        return math.sqrt(self.accel_x_g**2 + self.accel_y_g**2 + self.accel_z_g**2)

    @property
    def gyro_rms_dps(self) -> float:
        return math.sqrt(
            (self.gyro_x_dps**2 + self.gyro_y_dps**2 + self.gyro_z_dps**2) / 3.0
        )


@dataclasses.dataclass(frozen=True)
class WatchdogStatus:
    """Result returned by `SensorWatchdog.check()` at each 10 Hz tick."""

    healthy: bool
    degraded: bool
    fault_codes: tuple[str, ...]
    new_fault_triggered: bool


class SensorWatchdog:
    """Detects I2C NACK/errors, frozen MPU6050 readings, and stuck-HIGH PIR sensor.

    Thresholds (at 10 Hz):
        - Frozen IMU: > 20 consecutive identical readings (zero delta > 2 s)
        - Stuck-HIGH PIR: > 30.0 s continuous HIGH
        - I2C errors: any sensor read exception flags fault immediately
    """

    def __init__(
        self,
        frozen_imu_limit: int = 20,
        pir_stuck_high_s: float = 30.0,
        fault_log_cooldown_s: float = 30.0,
    ) -> None:
        self.frozen_imu_limit = frozen_imu_limit
        self.pir_stuck_high_s = pir_stuck_high_s
        self.fault_log_cooldown_s = fault_log_cooldown_s
        self.reset()

    def reset(self) -> None:
        self._last_imu_tuple: Optional[tuple[float, ...]] = None
        self._frozen_imu_count: int = 0
        self._pir_high_elapsed_s: float = 0.0
        self._last_t: Optional[float] = None
        self._last_fault_logged_t: float = -1e9
        self._active_faults: set[str] = set()

    def check(
        self,
        timestamp_s: float,
        imu: Optional[ImuSample] = None,
        pir_state: Optional[int] = None,
        i2c_error: bool = False,
        hal: Optional["EdgeHAL"] = None,
        current_channel: int = PRIMARY_CHANNEL,
    ) -> WatchdogStatus:
        dt = 0.1 if self._last_t is None else max(0.0, float(timestamp_s) - self._last_t)
        self._last_t = float(timestamp_s)

        faults: list[str] = []
        if i2c_error or imu is None or pir_state is None:
            faults.append("i2c_nack_or_error")

        if imu is not None:
            cur = (
                round(imu.accel_x_g, 5),
                round(imu.accel_y_g, 5),
                round(imu.accel_z_g, 5),
                round(imu.gyro_x_dps, 4),
                round(imu.gyro_y_dps, 4),
                round(imu.gyro_z_dps, 4),
            )
            if self._last_imu_tuple is not None and cur == self._last_imu_tuple:
                self._frozen_imu_count += 1
            else:
                self._frozen_imu_count = 0
                self._last_imu_tuple = cur
            if self._frozen_imu_count > self.frozen_imu_limit:
                faults.append("imu_frozen")

        if pir_state is not None:
            if int(pir_state) == 1:
                self._pir_high_elapsed_s += dt
            else:
                self._pir_high_elapsed_s = 0.0
            if self._pir_high_elapsed_s > self.pir_stuck_high_s:
                faults.append("pir_stuck_high")

        new_fault = False
        fault_set = set(faults)
        if fault_set and (
            not fault_set.issubset(self._active_faults)
            or (timestamp_s - self._last_fault_logged_t) >= self.fault_log_cooldown_s
        ):
            new_fault = True
            self._last_fault_logged_t = float(timestamp_s)
            if hal is not None:
                ev = ForensicEvent(
                    rtc_epoch=hal.read_rtc_unix(),
                    event_code=EVENT_SENSOR_FAULT,
                    jammer_type=JAMMER_NONE,
                    ch_before=current_channel,
                    ch_after=current_channel,
                    snr_drop_x2=0,
                    flags=build_flags(sensor_degraded=True),
                    seq_lo=hal.next_seq_lo(),
                )
                hal.write_eeprom_record(ev)
        self._active_faults = fault_set

        return WatchdogStatus(
            healthy=len(faults) == 0,
            degraded=len(faults) > 0,
            fault_codes=tuple(faults),
            new_fault_triggered=new_fault,
        )


def load_backup_profiles_from_env() -> dict[int, str]:
    """Load station-mode failover SSID mapping from BACKUP_PROFILES_JSON env var."""
    raw = os.environ.get("BACKUP_PROFILES_JSON", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return {int(k): str(v) for k, v in parsed.items()}
    except Exception as exc:
        logger.warning("Invalid BACKUP_PROFILES_JSON (%s); ignoring.", exc)
        return {}


class EdgeHAL(ABC):
    """Abstract Hardware Abstraction Layer for the Raspberry Pi 3 sensor suite."""

    @abstractmethod
    def read_imu(self) -> ImuSample:
        """Read MPU6050 (I2C Bus 1, addr 0x69)."""

    @abstractmethod
    def read_pir(self) -> int:
        """Read HC-SR501 PIR digital state on GPIO 17 (0 or 1)."""

    @abstractmethod
    def read_rtc_unix(self) -> int:
        """Read DS3231 RTC UTC epoch seconds (I2C Bus 1, addr 0x68)."""

    @abstractmethod
    def next_seq_lo(self) -> int:
        """Return next rolling 8-bit sequence counter for forensic records."""

    @abstractmethod
    def write_eeprom_record(self, record: ForensicEvent) -> int:
        """Hash-chain and write a 16-byte record to AT24C32 (I2C Bus 1, addr 0x57)."""

    @abstractmethod
    def read_eeprom_records(self) -> list[ForensicEvent]:
        """Read all written 16-byte records from AT24C32 (without silently dropping tampered ones)."""

    @abstractmethod
    def channel_hop(
        self,
        target_channel: Optional[int] = None,
        ch_scores: Optional[dict[int, float]] = None,
    ) -> bool:
        """Perform adaptive Wi-Fi failover on `wlan0` (station `nmcli` or AP/monitor `iw`)."""


class MockEdgeHAL(EdgeHAL):
    """Desktop mock HAL implementing exact 4 KB AT24C32 page writes and SHA-256 hash chaining."""

    def __init__(
        self,
        initial_channel: int = PRIMARY_CHANNEL,
        eeprom_backing_path: Optional[Path] = None,
    ) -> None:
        self.current_channel: int = initial_channel
        self.hop_history: list[tuple[int, int, int]] = []  # (ts, from_ch, to_ch)
        self._eeprom = bytearray(b"\xFF" * AT24C32_CAPACITY_BYTES)
        self._write_slot: int = 0
        self._records_written: int = 0
        self._seq_counter: int = 0
        self._prev_hash: bytes = GENESIS_CHAIN_HASH
        self._mock_imu = ImuSample(0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        self._mock_pir: int = 0
        self._mock_rtc_unix: Optional[int] = None
        self.eeprom_backing_path = eeprom_backing_path
        if eeprom_backing_path and eeprom_backing_path.exists():
            raw = eeprom_backing_path.read_bytes()
            if len(raw) == AT24C32_CAPACITY_BYTES:
                self._eeprom[:] = raw
                _ok, _bad, existing = verify_raw_eeprom_dump(raw)
                self._records_written = len(existing)
                self._write_slot = len(existing) % MAX_FORENSIC_RECORDS
                if existing:
                    self._prev_hash = existing[-1].chain_hash
                    self._seq_counter = (existing[-1].seq_lo + 1) & 0xFF

    def set_mock_sensors(
        self,
        imu: Optional[ImuSample] = None,
        pir_state: Optional[int] = None,
        rtc_unix: Optional[int] = None,
    ) -> None:
        if imu is not None:
            self._mock_imu = imu
        if pir_state is not None:
            self._mock_pir = 1 if pir_state else 0
        if rtc_unix is not None:
            self._mock_rtc_unix = int(rtc_unix)

    def read_imu(self) -> ImuSample:
        return self._mock_imu

    def read_pir(self) -> int:
        return self._mock_pir

    def read_rtc_unix(self) -> int:
        if self._mock_rtc_unix is not None:
            return self._mock_rtc_unix
        return int(time.time())

    def next_seq_lo(self) -> int:
        val = self._seq_counter & 0xFF
        self._seq_counter = (self._seq_counter + 1) & 0xFF
        return val

    def raw_eeprom_bytes(self) -> bytes:
        return bytes(self._eeprom)

    def tamper_byte(self, byte_offset: int, xor_mask: int = 0x01) -> None:
        """Test helper: flip bits inside the simulated AT24C32 image."""
        self._eeprom[byte_offset] ^= xor_mask

    def write_eeprom_record(self, record: ForensicEvent) -> int:
        chained = record.with_chain_hash(self._prev_hash)
        packed = chained.pack()
        offset = (self._write_slot % MAX_FORENSIC_RECORDS) * FORENSIC_RECORD_SIZE
        # Honor exact 32-byte AT24C32 page boundaries
        for chunk_off, chunk in split_at24c32_page_writes(offset, packed):
            self._eeprom[chunk_off : chunk_off + len(chunk)] = chunk
        self._prev_hash = chained.chain_hash
        self._write_slot += 1
        self._records_written = min(self._records_written + 1, MAX_FORENSIC_RECORDS)
        if self.eeprom_backing_path:
            self.eeprom_backing_path.write_bytes(bytes(self._eeprom))
        logger.info(
            "Mock AT24C32[0x%02X] wrote 16B chained record at offset %d (slot %d, hash=%s)",
            AT24C32_I2C_ADDR,
            offset,
            self._write_slot - 1,
            chained.chain_hash.hex(),
        )
        return offset

    def read_eeprom_records(self) -> list[ForensicEvent]:
        records: list[ForensicEvent] = []
        empty_slot = b"\xFF" * FORENSIC_RECORD_SIZE
        for slot in range(self._records_written):
            offset = slot * FORENSIC_RECORD_SIZE
            chunk = bytes(self._eeprom[offset : offset + FORENSIC_RECORD_SIZE])
            if chunk == empty_slot:
                continue
            records.append(ForensicEvent.unpack(chunk))
        return records

    def channel_hop(
        self,
        target_channel: Optional[int] = None,
        ch_scores: Optional[dict[int, float]] = None,
    ) -> bool:
        old_ch = self.current_channel
        new_ch = (
            int(target_channel)
            if target_channel is not None
            else select_best_channel(old_ch, ch_scores=ch_scores)
        )
        self.current_channel = new_ch
        self.hop_history.append((self.read_rtc_unix(), old_ch, new_ch))
        logger.info("Mock %s adaptive channel hop: Ch %d -> Ch %d", WIFI_INTERFACE, old_ch, new_ch)
        return True


def _bcd_to_int(bcd: int) -> int:
    return ((bcd >> 4) * 10) + (bcd & 0x0F)


class RaspberryPi3HAL(EdgeHAL):
    """Real Embedded Linux driver for Raspberry Pi 3 (`smbus2.i2c_rdwr` + `RPi.GPIO` + `nmcli`/`iw`)."""

    _MPU_PWR_MGMT_1 = 0x6B
    _MPU_ACCEL_XOUT_H = 0x3B
    _MPU_ACCEL_SCALE_2G = 16384.0
    _MPU_GYRO_SCALE_250DPS = 131.0

    def __init__(
        self,
        i2c_bus_id: int = I2C_BUS_ID,
        mpu_addr: int = MPU6050_I2C_ADDR,
        rtc_addr: int = DS3231_I2C_ADDR,
        eeprom_addr: int = AT24C32_I2C_ADDR,
        pir_pin: int = PIR_GPIO_BCM_PIN,
        wifi_iface: str = WIFI_INTERFACE,
        backup_profiles: Optional[dict[int, str]] = None,
    ) -> None:
        try:
            import RPi.GPIO as GPIO  # type: ignore[import-not-found]
            import smbus2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "RaspberryPi3HAL requires 'smbus2' and 'RPi.GPIO'. "
                "Use MockEdgeHAL when running on a desktop/cloud host."
            ) from exc

        self._gpio = GPIO
        self._smbus2 = smbus2
        self._bus = smbus2.SMBus(i2c_bus_id)
        self.mpu_addr = mpu_addr
        self.rtc_addr = rtc_addr
        self.eeprom_addr = eeprom_addr
        self.pir_pin = pir_pin
        self.wifi_iface = wifi_iface
        self.backup_profiles = (
            backup_profiles if backup_profiles is not None else load_backup_profiles_from_env()
        )
        self.current_channel = PRIMARY_CHANNEL

        # Wake MPU6050 (clear sleep bit)
        self._bus.write_byte_data(self.mpu_addr, self._MPU_PWR_MGMT_1, 0x00)
        # Configure HC-SR501 PIR digital input on BCM GPIO 17
        self._gpio.setmode(self._gpio.BCM)
        self._gpio.setup(self.pir_pin, self._gpio.IN)

        # Resume hash chain from any existing AT24C32 ledger entries
        existing = self.read_eeprom_records()
        self._write_slot = len(existing) % MAX_FORENSIC_RECORDS
        self._prev_hash = existing[-1].chain_hash if existing else GENESIS_CHAIN_HASH
        self._seq_counter = (existing[-1].seq_lo + 1) & 0xFF if existing else 0

    def read_imu(self) -> ImuSample:
        block = self._bus.read_i2c_block_data(self.mpu_addr, self._MPU_ACCEL_XOUT_H, 14)
        ax, ay, az, _temp, gx, gy, gz = struct.unpack(">hhhhhhh", bytes(block))
        return ImuSample(
            accel_x_g=ax / self._MPU_ACCEL_SCALE_2G,
            accel_y_g=ay / self._MPU_ACCEL_SCALE_2G,
            accel_z_g=az / self._MPU_ACCEL_SCALE_2G,
            gyro_x_dps=gx / self._MPU_GYRO_SCALE_250DPS,
            gyro_y_dps=gy / self._MPU_GYRO_SCALE_250DPS,
            gyro_z_dps=gz / self._MPU_GYRO_SCALE_250DPS,
        )

    def read_pir(self) -> int:
        return int(self._gpio.input(self.pir_pin))

    def read_rtc_unix(self) -> int:
        import datetime as dt

        regs = self._bus.read_i2c_block_data(self.rtc_addr, 0x00, 7)
        second = _bcd_to_int(regs[0] & 0x7F)
        minute = _bcd_to_int(regs[1] & 0x7F)
        hour = _bcd_to_int(regs[2] & 0x3F)
        day = _bcd_to_int(regs[4] & 0x3F)
        month = _bcd_to_int(regs[5] & 0x1F)
        year = 2000 + _bcd_to_int(regs[6])
        return int(
            dt.datetime(year, month, day, hour, minute, second, tzinfo=dt.timezone.utc).timestamp()
        )

    def next_seq_lo(self) -> int:
        val = self._seq_counter & 0xFF
        self._seq_counter = (self._seq_counter + 1) & 0xFF
        return val

    def _at24c32_write_bytes(self, offset: int, data: bytes) -> None:
        """Write arbitrary bytes using 16-bit [hi, lo] address via smbus2.i2c_rdwr."""
        i2c_msg = self._smbus2.i2c_msg
        for chunk_off, chunk in split_at24c32_page_writes(offset, data):
            addr_hi = (chunk_off >> 8) & 0xFF
            addr_lo = chunk_off & 0xFF
            msg = i2c_msg.write(self.eeprom_addr, [addr_hi, addr_lo, *chunk])
            self._bus.i2c_rdwr(msg)
            time.sleep(AT24C32_WRITE_DELAY_S)  # 6 ms > 5 ms t_WR

    def _at24c32_read_bytes(self, offset: int, length: int) -> bytes:
        """Combined 16-bit address pointer write + sequential read via smbus2.i2c_rdwr."""
        i2c_msg = self._smbus2.i2c_msg
        addr_hi = (offset >> 8) & 0xFF
        addr_lo = offset & 0xFF
        write_msg = i2c_msg.write(self.eeprom_addr, [addr_hi, addr_lo])
        read_msg = i2c_msg.read(self.eeprom_addr, length)
        self._bus.i2c_rdwr(write_msg, read_msg)
        return bytes(read_msg)

    def write_eeprom_record(self, record: ForensicEvent) -> int:
        chained = record.with_chain_hash(self._prev_hash)
        packed = chained.pack()
        offset = (self._write_slot % MAX_FORENSIC_RECORDS) * FORENSIC_RECORD_SIZE
        self._at24c32_write_bytes(offset, packed)
        self._prev_hash = chained.chain_hash
        self._write_slot += 1
        return offset

    def read_eeprom_records(self) -> list[ForensicEvent]:
        records: list[ForensicEvent] = []
        empty_slot = b"\xFF" * FORENSIC_RECORD_SIZE
        for slot in range(MAX_FORENSIC_RECORDS):
            offset = slot * FORENSIC_RECORD_SIZE
            chunk = self._at24c32_read_bytes(offset, FORENSIC_RECORD_SIZE)
            if chunk == empty_slot:
                break
            records.append(ForensicEvent.unpack(chunk))
        return records

    def _get_interface_type(self) -> str:
        """Query `iw dev <iface> info` to distinguish managed vs AP/IBSS/monitor."""
        try:
            out = subprocess.check_output(
                ["iw", "dev", self.wifi_iface, "info"],
                text=True,
                timeout=2.0,
                stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                line = line.strip()
                if line.startswith("type "):
                    return line.split(None, 1)[1].strip().lower()
        except Exception:
            pass
        return "managed"

    def _get_survey_scores(self) -> dict[int, float]:
        try:
            out = subprocess.check_output(
                ["iw", "dev", self.wifi_iface, "survey", "dump"],
                text=True,
                timeout=2.0,
                stderr=subprocess.DEVNULL,
            )
            return parse_iw_survey_channel_scores(out)
        except Exception:
            return {}

    def channel_hop(
        self,
        target_channel: Optional[int] = None,
        ch_scores: Optional[dict[int, float]] = None,
    ) -> bool:
        """Adaptive multi-mode Wi-Fi failover on Raspberry Pi 3 (`nmcli` / `iw`)."""
        scores = ch_scores if ch_scores is not None else self._get_survey_scores()
        chosen = (
            int(target_channel)
            if target_channel is not None
            else select_best_channel(self.current_channel, ch_scores=scores)
        )
        iface_type = self._get_interface_type()

        try:
            if iface_type == "managed":
                backup_ssid = self.backup_profiles.get(chosen)
                if not backup_ssid:
                    logger.warning(
                        "%s is in managed (station) mode and no backup SSID is configured for Ch %d "
                        "(set BACKUP_PROFILES_JSON).",
                        self.wifi_iface,
                        chosen,
                    )
                    return False
                subprocess.run(
                    ["nmcli", "device", "wifi", "connect", backup_ssid, "ifname", self.wifi_iface],
                    check=True,
                    capture_output=True,
                    timeout=10.0,
                )
            elif iface_type in {"ap", "ibss", "monitor"}:
                subprocess.run(
                    ["iw", "dev", self.wifi_iface, "set", "channel", str(chosen)],
                    check=True,
                    capture_output=True,
                    timeout=3.0,
                )
            else:
                logger.error("Unsupported %s interface type '%s' for channel failover", self.wifi_iface, iface_type)
                return False

            self.current_channel = chosen
            return True
        except (subprocess.SubprocessError, FileNotFoundError) as exc:
            logger.error("Failover %s (%s) -> Ch %d failed: %s", self.wifi_iface, iface_type, chosen, exc)
            return False

    def close(self) -> None:
        self._bus.close()
        self._gpio.cleanup(self.pir_pin)


def create_hal(mode: str = "mock", **kwargs) -> EdgeHAL:
    """Factory returning `MockEdgeHAL` or `RaspberryPi3HAL`."""
    if mode == "mock":
        return MockEdgeHAL(**kwargs)
    if mode == "pi3":
        return RaspberryPi3HAL(**kwargs)
    raise ValueError(f"Unsupported HAL mode '{mode}'. Use 'mock' or 'pi3'.")
