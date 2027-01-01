"""
Realtime serijska povezava z napravo STM32.

Modul vsebuje LiveSerialReader, ki samodejno poišče STM32 napravo, vzpostavi
serijsko povezavo, zažene tok podatkov in neprekinjeno bere surove bajte.
Ob odklopu naprave ne pade, ampak čaka na ponovni priklop.
"""

import logging
import time
from collections.abc import Iterator

import serial
import serial.tools.list_ports

from src.config import (
    COMPRESSION_ON,
    SERIAL_BAUDRATE,
    SERIAL_COMMAND_DELAY_SECONDS,
    SERIAL_READ_SIZE,
    SERIAL_RECONNECT_DELAY_SECONDS,
    SERIAL_STREAM_DELAY_SECONDS,
    SERIAL_TIMEOUT_SECONDS,
    STM32_PID,
    STM32_VID,
)


class LiveSerialReader:
    """
    Realtime reader za STM32.

    Naloge readerja:
    - poišče STM32 napravo
    - vzpostavi serial povezavo
    - konfigurira stream
    - bere surove bajte
    - ob odklopu ne pade
    """

    def __init__(self, baudrate: int = SERIAL_BAUDRATE) -> None:
        """
        Inicializira reader brez aktivne povezave.

        Args:
            baudrate: int - hitrost serijske povezave (privzeto 115200)
        """
        self.baudrate = baudrate
        self.port: str | None = None
        self.connection: serial.Serial | None = None
        self.running = False

    def find_stm32_port(self) -> str | None:
        """
        Poišče STM32 napravo med vsemi serial napravami.

        Vrne:
        - '/dev/ttyACM0'
        - '/dev/ttyACM1'
        - None če naprave ni
        """
        for port in serial.tools.list_ports.comports():
            hwid = port.hwid.upper()

            if f"VID:PID={STM32_VID}:{STM32_PID}" in hwid:
                return port.device

        return None

    def connect(self) -> bool:
        """
        Poskusi vzpostaviti serial povezavo.

        Vrne:
        True  -> uspešna povezava
        False -> povezava ni uspela
        """
        # poisce port
        detected_port = self.find_stm32_port()

        if detected_port is None:
            logging.info("STM32 ni zaznan.")
            return False

        try:
            # ustvari serial povezavo
            self.connection = serial.Serial(
                detected_port,
                self.baudrate,
                timeout=SERIAL_TIMEOUT_SECONDS,
            )
            # shrani port
            self.port = detected_port
            logging.info("STM32 povezan na %s", self.port)
            return True

        except serial.SerialException as exc:
            logging.error("Napaka pri povezavi z STM32: %s", exc)
            self.connection = None
            self.port = None
            return False

    def is_connected(self) -> bool:
        """Preveri, ali je povezava odprta."""
        return self.connection is not None and self.connection.is_open

    def disconnect(self) -> None:
        """Zapre serijsko povezavo."""
        if self.connection and self.connection.is_open:
            self.connection.close()

        self.connection = None
        self.port = None
        logging.info("STM32 povezava zaprta.")

    def start_stream(self) -> None:
        """Konfigurira STM32 in zažene stream podatkov."""
        if not self.is_connected():
            raise RuntimeError("STM32 ni povezan.")

        assert self.connection is not None

        # ustavimo morebitni prejšnji stream
        self.connection.write(b"OFF\r\n")
        time.sleep(SERIAL_STREAM_DELAY_SECONDS)

        # vklopimo giroskop
        self.connection.write(b"CONFIG gyro 1\r\n")
        time.sleep(SERIAL_COMMAND_DELAY_SECONDS)

        # vklopimo pospeškometer
        self.connection.write(b"CONFIG accel 1\r\n")
        time.sleep(SERIAL_COMMAND_DELAY_SECONDS)

        # Magnetometra ne rabimo.
        self.connection.write(b"CONFIG mag 0\r\n")
        time.sleep(SERIAL_COMMAND_DELAY_SECONDS)

        # Vklopimo mikrofon
        self.connection.write(b"CONFIG mic 1\r\n")
        time.sleep(SERIAL_COMMAND_DELAY_SECONDS)

        # ukaz pošljemo vedno, ker si STM32 zapomni prejšnjo nastavitev
        if COMPRESSION_ON:
            self.connection.write(b"CONFIG comp 1\r\n")
        else:
            self.connection.write(b"CONFIG comp 0\r\n")
        time.sleep(SERIAL_COMMAND_DELAY_SECONDS)

        # počistimo stare podatke v bufferju
        self.connection.reset_input_buffer()

        # zaženemo stream
        self.connection.write(b"STREAM\r\n")
        time.sleep(SERIAL_STREAM_DELAY_SECONDS)

        # ponovno počistimo buffer
        self.connection.reset_input_buffer()
        logging.info("STM32 stream zagnan.")

    def stop_stream(self) -> None:
        """Ustavi stream."""
        if self.is_connected():
            assert self.connection is not None
            self.connection.write(b"OFF\r\n")
            logging.info("STM32 stream ustavljen.")

    def read_chunk(self, size: int = SERIAL_READ_SIZE) -> bytes:
        """
        Prebere blok surovih bajtov.

        Primer:
            ff ff 01 3a 22 ...
        """
        if not self.is_connected():
            raise RuntimeError("STM32 ni povezan.")

        assert self.connection is not None
        return self.connection.read(size)

    def read_stream(self) -> Iterator[bytes]:
        """
        Neprekinjeno bere surove bajte.

        Če se STM32 odklopi, program ne pade, ampak čaka na ponovni priklop.
        """
        self.running = True
        # glavna realtime zanka
        while self.running:
            # če STM ni povezan
            if not self.is_connected():
                # poskus povezave
                if not self.connect():
                    time.sleep(SERIAL_RECONNECT_DELAY_SECONDS)
                    continue

                try:
                    # po povezavi zazene stream
                    self.start_stream()
                except (RuntimeError, serial.SerialException) as exc:
                    logging.error("Napaka pri zagonu streama: %s", exc)
                    self.disconnect()
                    time.sleep(SERIAL_RECONNECT_DELAY_SECONDS)
                    continue

            try:
                # prebere blok bajtov
                data = self.read_chunk()
                if data:
                    # če smo dobili dejanske pod. vrne raw bajte
                    yield data

            except serial.SerialException as exc:
                logging.error("Napaka pri branju ali odklop STM32: %s", exc)
                self.disconnect()
                time.sleep(SERIAL_RECONNECT_DELAY_SECONDS)

    def stop(self) -> None:
        """Ustavi reader."""
        self.running = False
        self.stop_stream()
        self.disconnect()


def main() -> None:
    """
    Samostojni preizkus readerja: bere tok in izpisuje velikost blokov.
    """
    # konfiguracija loggerja
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )
    # ustvari reader
    reader = LiveSerialReader()

    try:
        # realtime branje streama
        for chunk in reader.read_stream():
            # izpis velikosti prejetega bloka
            print(f"Prejeto bajtov: {len(chunk)}")

    except KeyboardInterrupt:
        print("Ustavljanje realtime readerja...")

    finally:
        reader.stop()


if __name__ == "__main__":
    main()
