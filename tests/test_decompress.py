import struct

from src.config import PACKET_SYNC_MARKER as SYNC
from src.preprocessing.decompress import decompress, read_bits
from src.realtime.packet_parser import LivePacketParser
from tests.test_packet_parser import make_packet

# stisnjeni bajti v testih so izhod compress() iz compress.c


def test_read_bits():
    value, position = read_bits(bytes([0xA8]), 0, 3)
    assert value == 5
    assert position == 3

    value, position = read_bits(bytes([0xA8]), position, 2)
    assert value == 1
    assert position == 5


def test_negative_first_value():
    assert decompress(bytes([0xFD, 0xC0]), 8) == [-3]


def test_differences():
    assert decompress(bytes([0x0A, 0x0C, 0x1C]), 8) == [10, 12, 11]


def test_repetitions():
    assert decompress(bytes([0x05, 0x56]), 8) == [5, 5, 5, 5]


def test_absolute():
    assert decompress(bytes([0x64, 0xB9, 0x18]), 8) == [100, -100]


def test_16_bit_value():
    assert decompress(bytes([0x03, 0xE8, 0xC0]), 16) == [1000]


def test_compressed_mic_packet():
    data = bytes([0x0A, 0x0C, 0x1C])
    # zadnji bajt glave: 1 = stisnjeno
    chunk = b"\x04" + struct.pack("<H", len(data) - 1) + b"\x01" + data

    parser = LivePacketParser()
    packets = parser.feed(make_packet(1, 1234, chunk) + SYNC)

    assert packets[0]["chunks"][4] == [10, 12, 11]


def test_compressed_gyro_packet():
    data = bytes.fromhex("02f11a4f400b0f1403ae80d9d004d2fc")
    # zadnji bajt glave: 1 = stisnjeno
    chunk = b"\x01" + struct.pack("<H", len(data) - 1) + b"\x01" + data

    parser = LivePacketParser()
    packets = parser.feed(make_packet(1, 1234, chunk) + SYNC)

    assert packets[0]["chunks"][1] == [(753, 706, 59), (757, 729, -18), (750, 494, -4)]
