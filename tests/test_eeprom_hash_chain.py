"""Tests for AT24C32 16-byte SHA-256 hash-chained ledger, page splitting, and tamper detection."""

from __future__ import annotations

from common.hardware import (
    AT24C32_CAPACITY_BYTES,
    EVENT_BOOT,
    EVENT_CONFIRMED_JAMMING,
    EVENT_SENSOR_FAULT,
    FORENSIC_RECORD_SIZE,
    ForensicEvent,
    GENESIS_CHAIN_HASH,
    JAMMER_PERIODIC,
    MockEdgeHAL,
    build_flags,
    split_at24c32_page_writes,
    verify_eeprom_chain,
    verify_raw_eeprom_dump,
)


def test_16_byte_struct_pack_unpack_and_chain():
    ev0 = ForensicEvent(
        rtc_epoch=1_735_275_600,
        event_code=EVENT_BOOT,
        jammer_type=0,
        ch_before=1,
        ch_after=1,
        snr_drop_x2=0,
        flags=0,
        seq_lo=0,
    ).with_chain_hash(GENESIS_CHAIN_HASH)

    ev1 = ForensicEvent(
        rtc_epoch=1_735_275_610,
        event_code=EVENT_CONFIRMED_JAMMING,
        jammer_type=JAMMER_PERIODIC,
        ch_before=1,
        ch_after=11,
        snr_drop_x2=37,  # 18.5 dB
        flags=build_flags(pir_timeout=True, esp32_csi_active=True, channel_hop_ok=True),
        seq_lo=1,
    ).with_chain_hash(ev0.chain_hash)

    packed0 = ev0.pack()
    packed1 = ev1.pack()
    assert len(packed0) == FORENSIC_RECORD_SIZE == 16
    assert len(packed1) == FORENSIC_RECORD_SIZE == 16
    assert ForensicEvent.unpack(packed1) == ev1

    ok, bad_idx = verify_eeprom_chain([ev0, ev1])
    assert ok is True and bad_idx == -1


def test_32_byte_page_boundary_splitting():
    # Write crossing byte 32 page boundary
    chunks = split_at24c32_page_writes(28, b"ABCDEFGHIJ", page_size=32)
    assert chunks == [(28, b"ABCD"), (32, b"EFGHIJ")]

    # Aligned 16-byte forensic record never crosses a page boundary
    aligned = split_at24c32_page_writes(16, b"\x00" * 16, page_size=32)
    assert aligned == [(16, b"\x00" * 16)]

    # End of 4 KB EEPROM
    last_slot = AT24C32_CAPACITY_BYTES - 16
    assert split_at24c32_page_writes(last_slot, b"\xAA" * 16) == [(last_slot, b"\xAA" * 16)]


def test_single_bit_tamper_detection_and_raw_dump():
    hal = MockEdgeHAL(initial_channel=1)
    hal.set_mock_sensors(rtc_unix=1_735_275_900)

    for i, ev_code in enumerate((EVENT_BOOT, EVENT_CONFIRMED_JAMMING, EVENT_SENSOR_FAULT)):
        hal.write_eeprom_record(
            ForensicEvent(
                rtc_epoch=1_735_275_900 + i * 5,
                event_code=ev_code,
                jammer_type=2 if ev_code == EVENT_CONFIRMED_JAMMING else 0,
                ch_before=1,
                ch_after=6 if ev_code == EVENT_CONFIRMED_JAMMING else 1,
                snr_drop_x2=30 if ev_code == EVENT_CONFIRMED_JAMMING else 0,
                flags=build_flags(sensor_degraded=(ev_code == EVENT_SENSOR_FAULT)),
                seq_lo=hal.next_seq_lo(),
            )
        )

    ok_before, bad_before, recs = verify_raw_eeprom_dump(hal.raw_eeprom_bytes())
    assert ok_before is True and bad_before == -1 and len(recs) == 3

    # Flip one bit in record 1 payload (offset 16 + 4)
    hal.tamper_byte(16 + 4, 0x01)
    ok_after, bad_after, _ = verify_raw_eeprom_dump(hal.raw_eeprom_bytes())
    assert ok_after is False and bad_after == 1
