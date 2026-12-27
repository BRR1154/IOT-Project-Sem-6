"""Standalone CLI verifier for AT24C32 SHA-256 hash-chained forensic EEPROM ledgers.

Usage:
    python -m edge.verify_eeprom_ledger --dump path/to/eeprom.bin
    python -m edge.verify_eeprom_ledger --live   # reads real AT24C32 (I2C Bus 1, 0x57) on Pi 3
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

from common.hardware import (
    EVENT_CODE_NAMES,
    ForensicEvent,
    JAMMER_CODE_TO_NAME,
    create_hal,
    verify_eeprom_chain,
    verify_raw_eeprom_dump,
)


def format_record(idx: int, rec: ForensicEvent) -> dict[str, Any]:
    ts_iso = dt.datetime.fromtimestamp(rec.rtc_epoch, tz=dt.timezone.utc).isoformat()
    return {
        "index": idx,
        "rtc_epoch": rec.rtc_epoch,
        "timestamp_utc": ts_iso,
        "event": EVENT_CODE_NAMES.get(rec.event_code, f"UNKNOWN({rec.event_code})"),
        "jammer_type": JAMMER_CODE_TO_NAME.get(rec.jammer_type, f"unknown({rec.jammer_type})"),
        "ch_before": rec.ch_before,
        "ch_after": rec.ch_after,
        "snr_drop_db": rec.snr_drop_db,
        "flags": f"0x{rec.flags:02X}",
        "pir_timeout": rec.pir_timeout_override,
        "mobility_override": rec.mobility_override,
        "esp32_csi_active": rec.esp32_csi_active,
        "sensor_degraded": rec.sensor_degraded,
        "seq_lo": rec.seq_lo,
        "chain_hash": rec.chain_hash.hex(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit AT24C32 16-byte SHA-256 hash-chained ledger.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dump", type=Path, help="Path to a raw AT24C32 binary dump (.bin)")
    group.add_argument("--live", action="store_true", help="Read live AT24C32 on Raspberry Pi 3 I2C Bus 1")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    if args.dump:
        raw = args.dump.read_bytes()
        ok, bad_idx, records = verify_raw_eeprom_dump(raw)
    else:
        hal = create_hal(mode="pi3")
        records = hal.read_eeprom_records()
        ok, bad_idx = verify_eeprom_chain(records)

    report = {
        "chain_valid": ok,
        "first_tampered_index": bad_idx,
        "records_count": len(records),
        "records": [format_record(i, r) for i, r in enumerate(records)],
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "VALID" if ok else f"TAMPERED at record index {bad_idx}"
        print(f"AT24C32 Forensic Ledger Status: {status} ({len(records)} records)")
        for rec in report["records"]:
            print(
                f"  [{rec['index']:03d}] {rec['timestamp_utc']} | {rec['event']:<17} | "
                f"jam={rec['jammer_type']:<8} | Ch {rec['ch_before']}->{rec['ch_after']} | "
                f"snr_drop={rec['snr_drop_db']:4.1f} dB | flags={rec['flags']} | hash={rec['chain_hash']}"
            )
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
