"""
Glavna realtime zanka za klasifikacijo aktivnosti iz STM32 toka (konzola).

Modul poveže celotno verigo: branje serijskega toka, razčlenjevanje paketov,
polnjenje bufferjev, periodično inferenco IMU in mikrofonskega modela,
stabilizacijo napovedi in izpis stanja s pripadajočimi opozorili.
"""

import logging
import time
from collections import deque

import numpy as np
import torch

from src.config import (
    ACC_RESOLUTION,
    ACC_SAMPLE_RATE,
    BUFFER_READY_RATIO,
    CHUNK_ID_MIC,
    GYRO_RESOLUTION,
    GYRO_SAMPLE_RATE,
    IMU_BUFFER_SECONDS,
    IMU_CLASSES,
    IMU_MODEL_PATH,
    IMU_PREDICT_EVERY_SECONDS,
    MIC_CLASSES,
    MIC_IMAGE_SECONDS,
    MIC_MODEL_PATH,
    MIC_PREDICT_EVERY_SECONDS,
    MIC_RMS_SILENCE_THRESHOLD,
    MIC_SAMPLE_RATE,
    MIC_STFT_OVERLAP,
    MIC_STFT_WINDOW_SECONDS,
    NOTIFICATIONS,
    NUM_MIC_CLASSES,
    PRINT_EVERY_SECONDS,
    SILENCE_LABEL,
    IMU_STABLE_PREDICTION_RATIO,
    IMU_STABLE_PREDICTION_WINDOW,
    MIC_STABLE_PREDICTION_RATIO,
    MIC_STABLE_PREDICTION_WINDOW,
)
from src.model.cnn_model import CNNModel as IMUModel, load_imu_checkpoint
from src.model.cnn_model_mic import CNNModel as MicModel
from src.realtime.packet_parser import LivePacketParser
from src.realtime.prediction_stabilizer import PredictionStabilizer
from src.realtime.preproc_rt import MicRealtimePreprocessor, RealtimePreprocessor
from src.realtime.serial_reader import LiveSerialReader
from src.realtime.signal_buffer import SignalBuffer


# Mikrofon hrani zadnjih ~3 sekunde zvoka (en segment).
# 2.992 s * 8000 Hz = 23936 vzorcev.
MIC_MAXLEN = int(MIC_IMAGE_SECONDS * MIC_SAMPLE_RATE)


def load_mic_model() -> tuple[MicModel, float, float]:
    """
    Naloži za mikrofon naučen model.

    Poleg uteži modela naložimo še log_min in log_max.
    Ti vrednosti sta potrebni, da realtime spektrogram normaliziramo enako kot pri treningu.
    """

    checkpoint = torch.load(str(MIC_MODEL_PATH), map_location="cpu")
    model = MicModel(num_classes=NUM_MIC_CLASSES)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    log_min = float(checkpoint["log_min"])
    log_max = float(checkpoint["log_max"])
    return model, log_min, log_max


def run_imu_inference(
    model: IMUModel,
    preprocessor: RealtimePreprocessor,
    acc_window: np.ndarray | None,
    gyro_window: np.ndarray | None,
) -> str | None:
    """
    Izvede klasifikacijo aktivnosti iz ACC in GYRO okna.

    Vhod:
    - acc_window: zadnje ACC okno oblike (N, 3)
    - gyro_window: zadnje GYRO okno oblike (N, 3)

    Če buffer še nima dovolj podatkov, dobimo None in inference preskočimo.
    """
    if acc_window is None or gyro_window is None:
        return None

    # RealtimePreprocessor vrne pripravljene vhode za model - tensorje
    result = preprocessor.process(acc_window, gyro_window)
    if result is None:
        return None
    acc_t, gyro_t = result

    with torch.no_grad():
        output = model(acc_t, gyro_t)
        pred = output.argmax(dim=1).item()

    return IMU_CLASSES[pred]


def run_mic_inference(
    model: MicModel,
    preprocessor: MicRealtimePreprocessor,
    mic_buf: deque,
) -> tuple[str | None, float]:
    """
    Izvede klasifikacijo zvoka iz mikrofonskega bufferja.

    Mikrofon ima ločen buffer, ker njegovi podatki niso trojice x,y,z,
    ampak 1D audio vzorci.
    """

    # Če ni vzorcev inference preskočimo
    if len(mic_buf) < MIC_MAXLEN:
        return None, 0.0

    # Deque pretvorimo v NumPy array.
    # Mikrofon je A-law encoded, zato je dtype int8.
    samples = np.array(mic_buf, dtype=np.int8)
    tensor, rms = preprocessor.process(samples)

    # Če je signal tišina ali še ni dovolj dolg, preprocessor vrne None.
    if tensor is None:
        return SILENCE_LABEL, rms

    # Model uporabimo samo za napoved, zato gradienti niso potrebni.
    with torch.no_grad():
        output = model(tensor)
        pred = output.argmax(dim=1).item()

    # Številčni razred pretvorimo v tekstovno oznako.
    return MIC_CLASSES[pred], rms


# Kdaj smo nazadnje izpisali stanje, da konzola izpiše enkrat na sekundo.
last_print_time = 0.0


def print_status(imu_label: str | None, mic_label: str | None, rms: float) -> None:
    """
    Izpiše trenutno stanje sistema.

    Združi zadnjo IMU napoved in zadnjo MIC napoved.
    Če obstaja opozorilo za to kombinacijo, ga doda na konec izpisa.
    """
    global last_print_time

    # on_update se kliče po vsaki napovedi (do 10x na sekundo),
    # izpišemo pa samo enkrat na PRINT_EVERY_SECONDS.
    now = time.monotonic()
    if now - last_print_time < PRINT_EVERY_SECONDS:
        return
    last_print_time = now

    # Če IMU še ni dal napovedi, izpišemo vprašaj.
    imu_str = imu_label or "?"

    # Če mikrofon nima razreda, to obravnavamo kot tišino.
    if mic_label is None:
        mic_str = SILENCE_LABEL
        notif_str = ""
    else:
        mic_str = mic_label
        # Poiščemo obvestilo za kombinacijo IMU + MIC.
        notif = NOTIFICATIONS.get((imu_str, mic_label), "")
        notif_str = f"  →  {notif}" if notif else ""

    print(f"IMU={imu_str}  MIC={mic_str}  (rms={rms:.4f}){notif_str}")


def run_pipeline(on_update, reader):
    """
    Glavna realtime zanka.

    Tukaj:
    - naložimo modele,
    - pripravimo preprocessors,
    - odpremo realtime reader,
    - parsamo pakete,
    - polnimo bufferje,
    - periodično izvajamo inference.
    """

    # Nastavimo osnovni logging, da vidimo informacije o nalaganju in povezavi.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    # Naložimo IMU model.
    imu_model, log_ranges = load_imu_checkpoint(IMU_MODEL_PATH)
    logging.info("IMU model naložen: %s", IMU_MODEL_PATH)

    # Naložimo mikrofonski model in normalizacijske vrednosti.
    mic_model, log_min, log_max = load_mic_model()
    logging.info("Mic model naložen: %s", MIC_MODEL_PATH)

    # Preprocessor za ACC/GYRO pripravi spektrograme za IMU model.
    imu_preprocessor = RealtimePreprocessor(log_ranges)
    # Preprocessor za mikrofon, ki uporablja iste nastavitve kot training.
    mic_preprocessor = MicRealtimePreprocessor(
        log_min=log_min,
        log_max=log_max,
        sample_rate=MIC_SAMPLE_RATE,
        segment_seconds=MIC_IMAGE_SECONDS,
        stft_window_seconds=MIC_STFT_WINDOW_SECONDS,
        stft_overlap=MIC_STFT_OVERLAP,
        rms_threshold=MIC_RMS_SILENCE_THRESHOLD,
    )

    # Parser iz surovih bajtov naredi strukturirane pakete.
    parser = LivePacketParser()
    # Reader skrbi za serial povezavo s STM32 in vrača bajte
    # SignalBuffer skrbi za ACC in GYRO.
    # Sam pobere pravilne chunke, pretvori vrednosti v fizikalne enote in hrani ločeni okni za ACC in GYRO
    signal_buffer = SignalBuffer(
        window_seconds=IMU_BUFFER_SECONDS,
        acc_sample_rate=ACC_SAMPLE_RATE,
        gyro_sample_rate=GYRO_SAMPLE_RATE,
        acc_resolution=ACC_RESOLUTION,
        gyro_resolution=GYRO_RESOLUTION,
        ready_ratio=BUFFER_READY_RATIO,
    )
    # Mikrofon ostane v ločenem bufferju ker je 1D.
    mic_buf: deque = deque(maxlen=MIC_MAXLEN)

    # Ustvarimo stabilizatorja
    imu_stabilizer = PredictionStabilizer(
        window_size=IMU_STABLE_PREDICTION_WINDOW,
        min_ratio=IMU_STABLE_PREDICTION_RATIO,
    )

    mic_stabilizer = PredictionStabilizer(
        window_size=MIC_STABLE_PREDICTION_WINDOW,
        min_ratio=MIC_STABLE_PREDICTION_RATIO,
    )

    # kdaj smo nazadnje klicali vsak model (monotonic ne skoči, ko se ura sinhronizira)
    last_imu_time = time.monotonic()
    last_mic_time = time.monotonic()
    # Hranimo zadnje oznake za izpis
    last_imu_label: str | None = None
    last_mic_label: str | None = None
    last_rms = 0.0

    try:
        # prehod po blokih bajtov iz serial porta
        for chunk in reader.read_stream():
            # Parser lahko iz enega bloka dobi 0, 1 ali več kompletnih paketov.
            packets = parser.feed(chunk)

            for packet in packets:
                # chunks je slovar senzorskih podatkov znotraj paketa.
                # Ključi so CHUNK_ID_ACC, CHUNK_ID_GYRO, CHUNK_ID_MIC.
                chunks = packet.get("chunks", {})

                # ACC in GYRO vzorce damo v SignalBuffer.
                signal_buffer.add_packet(packet)

                # Mikrofon ostane posebej, ker 1D
                if CHUNK_ID_MIC in chunks:
                    mic_buf.extend(chunks[CHUNK_ID_MIC])

                now = time.monotonic()

                # IMU napoved na vsakih imu_predict_every_seconds sekund
                if now - last_imu_time >= IMU_PREDICT_EVERY_SECONDS:
                    last_imu_time = now

                    acc_window, gyro_window = signal_buffer.get_window()

                    imu_label = run_imu_inference(
                        imu_model,
                        imu_preprocessor,
                        acc_window,
                        gyro_window,
                    )
                    stable_imu_label = imu_stabilizer.update(imu_label)
                    # Če model vrne oznako, jo shranimo kot zadnje znano IMU stanje.
                    if stable_imu_label is not None:
                        last_imu_label = stable_imu_label
                    # po vsaki napovedi, da stran dobi svež rms in čas
                    on_update(last_imu_label, last_mic_label, last_rms)
                # MIC napoved na vsakih MIC_PREDICT_EVERY_SECONDS sekund
                if now - last_mic_time >= MIC_PREDICT_EVERY_SECONDS:
                    last_mic_time = now

                    mic_label, rms = run_mic_inference(
                        mic_model, mic_preprocessor, mic_buf
                    )
                    last_rms = rms
                    stable_mic_label = mic_stabilizer.update(mic_label)

                    if stable_mic_label is not None:
                        last_mic_label = stable_mic_label
                    on_update(last_imu_label, last_mic_label, last_rms)

    except KeyboardInterrupt:
        # CTRL + C
        print("\nUstavljanje...")
    finally:
        # izpis statisktike parserja
        stats = parser.stats()
        print(
            f"\nPaketi: {stats['valid_packets']} veljavnih / {stats['total_packets']} skupaj"
        )
        reader.stop()


if __name__ == "__main__":
    reader = LiveSerialReader()
    # print("run_pipeline zagnan")
    run_pipeline(print_status, reader)
