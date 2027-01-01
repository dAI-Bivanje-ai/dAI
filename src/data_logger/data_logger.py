import struct
import numpy as np
import serial
import serial.tools.list_ports
import time

from src.config import (
    CHUNK_ID_ACC,
    CHUNK_ID_GYRO,
    CHUNK_ID_MAG,
    CHUNK_ID_MIC,
    MIC_SAMPLE_RATE,
    PACKET_SYNC_MARKER,
    SERIAL_BAUDRATE,
    SERIAL_COMMAND_DELAY_SECONDS,
    SERIAL_READ_SIZE,
    SERIAL_TIMEOUT_SECONDS,
    STM32_PID,
    STM32_VID,
)

from src.preprocessing.decompress import decompress


class DataLogger:
    """Razred za branje in parsanje binarnih podatkov s plošče STM32."""

    DEFAULT_BAUDRATE: int = SERIAL_BAUDRATE

    def __init__(
        self,
        port: str | None = None,
        baudrate: int = DEFAULT_BAUDRATE,
    ) -> None:
        # None pomeni, da port poiščemo sami ob open()
        self.port = port
        self.baudrate = baudrate
        self.ser = None

    def find_stm32_port(self) -> str | None:
        """Poišče STM32 med serijskimi napravami po USB VID:PID."""
        for port in serial.tools.list_ports.comports():
            hwid = port.hwid.upper()

            if f"VID:PID={STM32_VID}:{STM32_PID}" in hwid:
                return port.device

        return None

    def open(self) -> None:
        """Odpre serijski port za komunikacijo s ploščo."""
        # vsaka plošča ima drugo ime porta, zato ga poiščemo po VID:PID
        if self.port is None:
            self.port = self.find_stm32_port()

        if self.port is None:
            raise RuntimeError("STM32 ni zaznan, preveri USB kabel.")

        print(f"STM32 na {self.port}")
        self.ser = serial.Serial(
            self.port, self.baudrate, timeout=SERIAL_TIMEOUT_SECONDS
        )

    def close(self) -> None:
        """Zapre serijski port, če je odprt."""
        if self.ser:
            self.ser.close()

    def read_raw(self, filename: str = "raw_data.bin") -> None:
        """
        Bere surove bajte s serijskega porta in jih shranjuje.

        Args:
            filename (str): Ime izhodne datoteke.
        """
        if not self.ser:
            raise RuntimeError("Port ni odprt")

        self.ser.write(b"OFF\r\n")
        time.sleep(1)

        self.ser.write(b"CONFIG gyro 1\r\n")
        time.sleep(SERIAL_COMMAND_DELAY_SECONDS)
        self.ser.write(b"CONFIG accel 1\r\n")
        time.sleep(SERIAL_COMMAND_DELAY_SECONDS)
        self.ser.write(b"CONFIG mag 0\r\n")
        time.sleep(SERIAL_COMMAND_DELAY_SECONDS)
        self.ser.write(b"CONFIG mic 1\r\n")
        time.sleep(SERIAL_COMMAND_DELAY_SECONDS)

        self.ser.reset_input_buffer()
        self.ser.write(b"STREAM\r\n")
        time.sleep(1)
        self.ser.reset_input_buffer()

        print(f"Snemanje v {filename}...")

        raw_data_file = open(filename, "wb")
        try:
            while True:
                data = self.ser.read(SERIAL_READ_SIZE)
                if data:
                    raw_data_file.write(data)
                    print(f"  {raw_data_file.tell()} bajtov", end="\r")
        except KeyboardInterrupt:
            pass
        finally:
            raw_data_file.close()
            self.ser.write(b"OFF\r\n")
            time.sleep(0.2)
            self.ser.write(b"LOG\r\n")
            time.sleep(0.2)

    def find_sync_markers(self, data: bytes) -> list[int]:
        """
        Poišče pozicije sync markerjev (0xFF 0xFF) v podatkih.

        Args:
            data (bytes): Surovi bajti iz datoteke.

        Returns:
            list[int]: Seznam pozicij sync markerjev.
        """
        positions = []
        for i in range(len(data) - 1):
            if data[i] == 0xFF and data[i + 1] == 0xFF:
                positions.append(i)
        return positions

    def unstuff(self, stuffed_data: bytes) -> bytes:
        """
        Odstrani byte stuffing iz payloada paketa.

        Bajt 0xFE označuje escape sekvenco - naslednji bajt
        XOR-amo z 0xFE, da dobimo originalno vrednost.

        Args:
            stuffed_data (bytes): Stuffani bajti payloada.

        Returns:
            bytes: Originalni (unstuffani) bajti.
        """
        i = 0
        result = bytearray()
        while i < len(stuffed_data):
            if stuffed_data[i] == 0xFE:
                if i + 1 >= len(stuffed_data):
                    break
                next_byte = stuffed_data[i + 1]
                original_byte = next_byte ^ 0xFE
                result.append(original_byte)
                i += 2
            else:
                result.append(stuffed_data[i])
                i += 1
        return bytes(result)

    def crc16_compute(self, data: bytes) -> int:
        """
        Izračuna CRC16-ANSI

        Args:
            data (bytes): Bajti za izračun CRC.

        Returns:
            int: Izračunana CRC16 vrednost.
        """
        crc = 0xFFFF
        for byte in data:
            crc ^= byte
            for _ in range(8):
                if crc & 1:
                    crc = (crc >> 1) ^ 0xA001
                else:
                    crc = crc >> 1
        return crc

    def parse_packet(self, raw_packet: bytes) -> dict | None:
        """
        Parsira en surov paket in vrne strukturirane podatke.

        Preveri sync marker, unstuffa payload, preveri CRC
        in parsira vse chunke s senzorskimi podatki.

        Args:
            raw_packet (bytes): Surovi bajti enega paketa
                (od sync markerja do naslednjega).

        Returns:
            dict | None: Slovar s podatki paketa ali None
                če je paket neveljaven.
        """
        if raw_packet[0:2] != PACKET_SYNC_MARKER:
            return None

        packet_counter = raw_packet[2]

        payload = self.unstuff(raw_packet[3:])

        timestamp = struct.unpack("<I", payload[0:4])[0]
        packet_size = struct.unpack("<H", payload[4:6])[0] + 1

        received_crc = struct.unpack("<H", payload[-2:])[0]
        computed_crc = self.crc16_compute(payload[:-2])
        if received_crc != computed_crc:
            return None

        chunks_data = payload[6:-2]
        pos = 0
        chunks = {}

        while pos < len(chunks_data):
            chunk_id = chunks_data[pos]
            chunk_size = struct.unpack("<H", chunks_data[pos + 1 : pos + 3])[0] + 1
            compressed = chunks_data[pos + 3]  # 0 = surovo, 1 = stisnjeno
            chunk_data = chunks_data[pos + 4 : pos + 4 + chunk_size]

            if chunk_id == CHUNK_ID_MIC:
                if compressed == 1:
                    samples = decompress(chunk_data, 8)
                else:
                    samples = np.frombuffer(chunk_data, dtype=np.int8).tolist()

            elif compressed == 1:
                # najprej vsi x, potem vsi y, potem vsi z
                values = decompress(chunk_data, 16)
                n = len(values) // 3

                x_values = values[:n]
                y_values = values[n : 2 * n]
                z_values = values[2 * n :]

                samples = []
                for i in range(n):
                    samples.append((x_values[i], y_values[i], z_values[i]))

            else:
                samples = []
                for i in range(0, chunk_size, 6):
                    x, y, z = struct.unpack("<hhh", chunk_data[i : i + 6])
                    samples.append((x, y, z))

            chunks[chunk_id] = samples
            pos += 4 + chunk_size

        return {
            "packet_counter": packet_counter,
            "timestamp": timestamp,
            "chunks": chunks,
        }

    def parse_file(self, filename: str) -> list[dict]:
        """
        Prebere binarno datoteko in poišče pakete.

        Args:
            filename (str): Pot do .bin datoteke.

        Returns:
            list[int]: Seznam pozicij sync markerjev.
        """
        with open(filename, "rb") as f:
            data = f.read()

        cleaned = bytearray()
        i = 0
        while i < len(data):

            if data[i] == 0x50 and data[i : i + 6] == b"Packet":

                end = data.find(b"\r\n", i)

                if end != -1:
                    i = end + 2
                    continue

            cleaned.append(data[i])
            i += 1

        positions = self.find_sync_markers(bytes(cleaned))
        packets = []

        for j in range(len(positions)):
            if j < len(positions) - 1:
                raw_packet = bytes(cleaned[positions[j] : positions[j + 1]])
            else:
                raw_packet = bytes(cleaned[positions[j] :])

            result = self.parse_packet(raw_packet)
            if result:
                packets.append(result)
        """
        print(f"Veljavnih paketov: {len(packets)}/{len(positions)}")
        for p in packets[:3]:
            print(
                f"  ts={p['timestamp']}ms, "
                f"counter={p['packet_counter']}, "
                f"chunki={list(p['chunks'].keys())}"
            )
        """

        return packets

    def save_data(self, filename: str, packets: list[dict]) -> None:
        """
        Shrani parsirane pakete v .npz datoteko.

        Iz paketov zbere timestampe in vzorce za vsak
        senzor ter jih shrani kot numpy arraye.

        Args:
            filename (str): Ime izhodne .npz datoteke.
            packets (list[dict]): Seznam parsiranih paketov
                iz parse_file().
        """
        t_gyro = []
        y_gyro = []
        t_acc = []
        y_acc = []
        t_mag = []
        y_mag = []
        t_mic = []
        y_mic = []

        for packet in packets:
            ts = packet["timestamp"]

            if CHUNK_ID_GYRO in packet["chunks"]:
                for sample in packet["chunks"][CHUNK_ID_GYRO]:
                    t_gyro.append(ts)
                    y_gyro.append(sample)

            if CHUNK_ID_ACC in packet["chunks"]:
                for sample in packet["chunks"][CHUNK_ID_ACC]:
                    t_acc.append(ts)
                    y_acc.append(sample)

            if CHUNK_ID_MAG in packet["chunks"]:
                for sample in packet["chunks"][CHUNK_ID_MAG]:
                    t_mag.append(ts)
                    y_mag.append(sample)
            if CHUNK_ID_MIC in packet["chunks"]:
                for i, sample in enumerate(packet["chunks"][CHUNK_ID_MIC]):
                    t_mic.append(ts + i * (1000 / MIC_SAMPLE_RATE))
                    y_mic.append(sample)

        np.savez(
            filename,
            t_gyro=np.array(t_gyro),
            y_gyro=np.array(y_gyro),
            t_acc=np.array(t_acc),
            y_acc=np.array(y_acc),
            t_mag=np.array(t_mag),
            y_mag=np.array(y_mag),
            t_mic=np.array(t_mic),
            y_mic=np.array(y_mic),
        )


if __name__ == "__main__":
    logger = DataLogger()
    logger.open()
    logger.read_raw("seja.bin")
    logger.close()
