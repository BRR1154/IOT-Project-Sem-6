"""Raspberry Pi 3 hardware configuration, pin map, 16-byte EEPROM struct, and HAL.

Target Edge Node: Standalone Raspberry Pi 3 (Embedded Linux, Python 3).
Exact Bus & Pin Map:
    - Wi-Fi Telemetry: Built-in 2.4 GHz `wlan0` (Ch 1 = 2412 MHz -> Ch 11 = 2462 MHz)
    - MPU6050 6-Axis IMU: I2C Bus 1, address 0x69 (AD0 pulled HIGH to avoid DS3231 collision)
    - HC-SR501 PIR Sensor: Digital output on BCM GPIO 17
    - DS3231 RTC: I2C Bus 1, address 0x68
    - AT24C32 EEPROM: I2C Bus 1, address 0x57 (4 KB battery-backed offline forensic store)
"""

from __future__ import annotations

import dataclasses
import logging
import math
import struct
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# --- Canonical Raspberry Pi 3 Bus & Pin Constants ---
WIFI_INTERFACE: str = "wlan0"
PRIMARY_CHANNEL: int = 1
PRIMARY_FREQ_MHZ: int = 2412
BACKUP_CHANNEL: int = 11
BACKUP_FREQ_MHZ: int = 2462

I2C_BUS_ID: int = 1
MPU6050_I2C_ADDR: int = 0x69  # AD0 pulled HIGH
DS3231_I2C_ADDR: int = 0x68
AT24C32_I2C_ADDR: int = 0x57
AT24C32_CAPACITY_BYTES: int = 4096
AT24C32_PAGE_SIZE_BYTES: int = 32
PIR_GPIO_BCM_PIN: int = 17

# 16-byte little-endian forensic event record stored in AT24C32 EEPROM
# Layout:
#   uint32 timestamp_unix      (4 B) - DS3231 RTC UTC epoch seconds
#   uint8  event_code          (1 B) - class ID (0x03 = Confirmed_Jamming)
#   uint8  channel_transition  (1 B) - (old_ch << 4) | (new_ch & 0x0F)
#   int16  rssi_dbm_x10        (2 B) - RSSI * 10 (0.1 dBm resolution)
#   int16  snr_db_x10          (2 B) - SNR * 10 (0.1 dB resolution)
#   uint16 retry_rate_x1000    (2 B) - retry rate * 1000 (0..1000)
#   uint16 rf_prob_x1000       (2 B) - Stage-1 anomaly prob * 1000 (0..1000)
#   uint8  flags               (1 B) - bit0=pir, bit1=imu_moving, bit2=pir_timeout, bit3=hop_ok
#   uint8  crc8                (1 B) - CRC-8/SMBUS over bytes 0..14
FORENSIC_STRUCT_FMT: str = "<IBBhhHHBB"
FORENSIC_RECORD_SIZE: int = struct.calcsize(FORENSIC_STRUCT_FMT)
assert FORENSIC_RECORD_SIZE == 16, f"Expected 16-byte record, got {FORENSIC_RECORD_SIZE}"
MAX_FORENSIC_RECORDS: int = AT24C32_CAPACITY_BYTES // FORENSIC_RECORD_SIZE  # 256 records

FLAG_PIR_ACTIVE: int = 1 << 0
FLAG_IMU_MOVING: int = 1 << 1
FLAG_PIR_TIMEOUT_OVERRIDE: int = 1 << 2
FLAG_CHANNEL_HOP_OK: int = 1 << 3


def compute_crc8(data: bytes) -> int:
    """Compute CRC-8/SMBUS (polynomial 0x07) over the given bytes."""
    crc = 0x00
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


@dataclasses.dataclass(frozen=True)
class ForensicEvent:
    """Timestamped 16-byte forensic event logged to AT24C32 EEPROM on Confirmed_Jamming."""

    timestamp_unix: int
    event_code: int
    old_channel: int
    new_channel: int
    rssi_dbm: float
    snr_db: float
    packet_retry_rate: float
    rf_anomaly_prob: float
    pir_active: bool = False
    imu_moving: bool = False
    pir_timeout_override: bool = False
    channel_hop_ok: bool = False

    def pack(self) -> bytes:
        """Pack event into an exact 16-byte CRC-protected binary struct."""
        ch_byte = ((self.old_channel & 0x0F) << 4) | (self.new_channel & 0x0F)
        rssi_x10 = int(max(-32768, min(32767, round(self.rssi_dbm * 10.0))))
        snr_x10 = int(max(-32768, min(32767, round(self.snr_db * 10.0))))
        retry_x1000 = int(max(0, min(1000, round(self.packet_retry_rate * 1000.0))))
        prob_x1000 = int(max(0, min(1000, round(self.rf_anomaly_prob * 1000.0))))
        flags = (
            (FLAG_PIR_ACTIVE if self.pir_active else 0)
            | (FLAG_IMU_MOVING if self.imu_moving else 0)
            | (FLAG_PIR_TIMEOUT_OVERRIDE if self.pir_timeout_override else 0)
            | (FLAG_CHANNEL_HOP_OK if self.channel_hop_ok else 0)
        )
        payload = struct.pack(
            FORENSIC_STRUCT_FMT[:-1],
            int(self.timestamp_unix) & 0xFFFFFFFF,
            int(self.event_code) & 0xFF,
            ch_byte,
            rssi_x10,
            snr_x10,
            retry_x1000,
            prob_x1000,
            flags,
        )
        crc = compute_crc8(payload)
        return payload + struct.pack("<B", crc)

    @classmethod
    def unpack(cls, raw: bytes) -> "ForensicEvent":
        """Unpack and CRC-verify a 16-byte forensic record from AT24C32 EEPROM."""
        if len(raw) != FORENSIC_RECORD_SIZE:
            raise ValueError(f"Expected {FORENSIC_RECORD_SIZE} bytes, got {len(raw)}")
        payload, expected_crc = raw[:-1], raw[-1]
        actual_crc = compute_crc8(payload)
        if actual_crc != expected_crc:
            raise ValueError(
                f"EEPROM CRC-8 mismatch: expected 0x{expected_crc:02X}, got 0x{actual_crc:02X}"
            )
        ts, code, ch_byte, rssi_x10, snr_x10, retry_x1000, prob_x1000, flags, _ = (
            struct.unpack(FORENSIC_STRUCT_FMT, raw)
        )
        return cls(
            timestamp_unix=ts,
            event_code=code,
            old_channel=(ch_byte >> 4) & 0x0F,
            new_channel=ch_byte & 0x0F,
            rssi_dbm=rssi_x10 / 10.0,
            snr_db=snr_x10 / 10.0,
            packet_retry_rate=retry_x1000 / 1000.0,
            rf_anomaly_prob=prob_x1000 / 1000.0,
            pir_active=bool(flags & FLAG_PIR_ACTIVE),
            imu_moving=bool(flags & FLAG_IMU_MOVING),
            pir_timeout_override=bool(flags & FLAG_PIR_TIMEOUT_OVERRIDE),
            channel_hop_ok=bool(flags & FLAG_CHANNEL_HOP_OK),
        )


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
    def write_eeprom_record(self, record: ForensicEvent) -> int:
        """Write a 16-byte forensic record to AT24C32 (I2C Bus 1, addr 0x57).

        Returns the byte offset where the record was stored.
        """

    @abstractmethod
    def read_eeprom_records(self) -> list[ForensicEvent]:
        """Read and CRC-verify all written 16-byte records from AT24C32."""

    @abstractmethod
    def channel_hop(self, target_channel: int = BACKUP_CHANNEL) -> bool:
        """Perform defensive Wi-Fi channel hop on `wlan0` (Ch 1 -> Ch 11)."""


class MockEdgeHAL(EdgeHAL):
    """Desktop mock HAL implementing exact 4 KB AT24C32 EEPROM ring-buffer semantics."""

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
        self._mock_imu = ImuSample(0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        self._mock_pir: int = 0
        self._mock_rtc_unix: Optional[int] = None
        self.eeprom_backing_path = eeprom_backing_path
        if eeprom_backing_path and eeprom_backing_path.exists():
            raw = eeprom_backing_path.read_bytes()
            if len(raw) == AT24C32_CAPACITY_BYTES:
                self._eeprom[:] = raw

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

    def write_eeprom_record(self, record: ForensicEvent) -> int:
        packed = record.pack()
        offset = (self._write_slot % MAX_FORENSIC_RECORDS) * FORENSIC_RECORD_SIZE
        self._eeprom[offset : offset + FORENSIC_RECORD_SIZE] = packed
        self._write_slot += 1
        self._records_written = min(self._records_written + 1, MAX_FORENSIC_RECORDS)
        if self.eeprom_backing_path:
            self.eeprom_backing_path.write_bytes(bytes(self._eeprom))
        logger.info(
            "Mock AT24C32[0x%02X] wrote 16B record at offset %d (slot %d)",
            AT24C32_I2C_ADDR,
            offset,
            self._write_slot - 1,
        )
        return offset

    def read_eeprom_records(self) -> list[ForensicEvent]:
        records: list[ForensicEvent] = []
        for slot in range(self._records_written):
            offset = slot * FORENSIC_RECORD_SIZE
            chunk = bytes(self._eeprom[offset : offset + FORENSIC_RECORD_SIZE])
            if chunk == b"\xFF" * FORENSIC_RECORD_SIZE:
                continue
            records.append(ForensicEvent.unpack(chunk))
        return records

    def channel_hop(self, target_channel: int = BACKUP_CHANNEL) -> bool:
        old_ch = self.current_channel
        self.current_channel = int(target_channel)
        self.hop_history.append((self.read_rtc_unix(), old_ch, self.current_channel))
        logger.info(
            "Mock %s channel hop: Ch %d -> Ch %d",
            WIFI_INTERFACE,
            old_ch,
            self.current_channel,
        )
        return True


def _bcd_to_int(bcd: int) -> int:
    return ((bcd >> 4) * 10) + (bcd & 0x0F)


class RaspberryPi3HAL(EdgeHAL):
    """Real Embedded Linux driver for standalone Raspberry Pi 3 (`smbus2` + `RPi.GPIO`)."""

    # MPU6050 registers (I2C Bus 1, 0x69 with AD0 pulled HIGH)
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
        self._bus = smbus2.SMBus(i2c_bus_id)
        self.mpu_addr = mpu_addr
        self.rtc_addr = rtc_addr
        self.eeprom_addr = eeprom_addr
        self.pir_pin = pir_pin
        self.wifi_iface = wifi_iface
        self._write_slot = 0

        # Wake MPU6050 (clear sleep bit)
        self._bus.write_byte_data(self.mpu_addr, self._MPU_PWR_MGMT_1, 0x00)

        # Configure HC-SR501 PIR digital input on BCM GPIO 17
        self._gpio.setmode(self._gpio.BCM)
        self._gpio.setup(self.pir_pin, self._gpio.IN)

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
        return int(dt.datetime(year, month, day, hour, minute, second, tzinfo=dt.timezone.utc).timestamp())

    def write_eeprom_record(self, record: ForensicEvent) -> int:
        packed = record.pack()
        offset = (self._write_slot % MAX_FORENSIC_RECORDS) * FORENSIC_RECORD_SIZE
        # AT24C32 uses 16-bit big-endian memory address + up to 32B page write
        mem_hi = (offset >> 8) & 0xFF
        mem_lo = offset & 0xFF
        self._bus.write_i2c_block_data(self.eeprom_addr, mem_hi, [mem_lo, *packed])
        time.sleep(0.01)  # AT24C32 internal write-cycle time (~5 ms max)
        self._write_slot += 1
        return offset

    def read_eeprom_records(self) -> list[ForensicEvent]:
        records: list[ForensicEvent] = []
        for slot in range(MAX_FORENSIC_RECORDS):
            offset = slot * FORENSIC_RECORD_SIZE
            self._bus.write_i2c_block_data(
                self.eeprom_addr, (offset >> 8) & 0xFF, [offset & 0xFF]
            )
            chunk = bytes(
                self._bus.read_i2c_block_data(self.eeprom_addr, 0, FORENSIC_RECORD_SIZE)
            )
            if chunk == b"\xFF" * FORENSIC_RECORD_SIZE:
                break
            try:
                records.append(ForensicEvent.unpack(chunk))
            except ValueError:
                logger.warning("Skipping corrupt AT24C32 record at slot %d", slot)
        return records

    def channel_hop(self, target_channel: int = BACKUP_CHANNEL) -> bool:
        """Execute defensive Wi-Fi channel switch on `wlan0` via standard Linux `iw`."""
        try:
            subprocess.run(
                ["iw", "dev", self.wifi_iface, "set", "channel", str(int(target_channel))],
                check=True,
                capture_output=True,
                timeout=3.0,
            )
            return True
        except (subprocess.SubprocessError, FileNotFoundError) as exc:
            logger.error("Failed to hop %s to Ch %d: %s", self.wifi_iface, target_channel, exc)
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
