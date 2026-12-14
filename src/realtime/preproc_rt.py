"""
Realtime predobdelava IMU in mikrofonskih signalov v spektrograme.

Modul vsebuje dva preprocessorja, ki surove realtime signale pretvorita v
enako oblikovane spektrograme kot pri učenju modelov, da lahko realtime
napovedi uporabljajo iste uteži. Vrneta zadnji segment, pripravljen za model.
"""

import numpy as np
import torch

from src.config import (
    ACC_FFT_WINDOW,
    GYRO_FFT_WINDOW,
    IMU_AXES,
    IMU_FFT_OVERLAP,
    IMU_FRAMES_PER_IMAGE,
    LOG_EPSILON,
)
from src.preprocessing.alaw import alaw_decode_all
from src.preprocessing.filters import bandpass_mic
from src.preprocessing.stft import (
    compute_spectrograms,
    compute_spectrograms_1d,
    group_spectrograms,
    scale_log_spectrograms,
)
from src.preprocessing.windower import window_signal, window_signal_seconds


class RealtimePreprocessor:
    """
    Realtime priprava ACC in GYRO signalov v spektrograme.

    Vhod:
        acc_window  -> zadnje okno pospeškometra, oblika (N, 3)
        gyro_window -> zadnje okno giroskopa, oblika (N, 3)

    Izhod:
        acc_spec  -> zadnji ACC spektrogramski segment
        gyro_spec -> zadnji GYRO spektrogramski segment
    """

    def __init__(self, log_ranges: dict) -> None:
        """
        Nastavi velikosti FFT oken in dolžino segmenta, enake kot pri učenju.
        """
        # ista FFT okna kot pri treningu
        self.acc_window_size = ACC_FFT_WINDOW
        self.gyro_window_size = GYRO_FFT_WINDOW

        # koliko FFT frame-ov gre v eno sliko
        self.segment_length = IMU_FRAMES_PER_IMAGE

        # min in max iz treninga, z njima normaliziramo (isto kot pri mikrofonu)
        self.log_ranges = log_ranges

    def process(
        self,
        acc_window: np.ndarray,
        gyro_window: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """
        Pripravi spektrograma za zadnje ACC in GYRO okno.

        Če še ni dovolj podatkov za cel segment, vrne None.
        """

        acc_spec = self.build_sensor_spectrogram(
            signal=acc_window,
            window_size=self.acc_window_size,
        )

        gyro_spec = self.build_sensor_spectrogram(
            signal=gyro_window,
            window_size=self.gyro_window_size,
        )

        if acc_spec is None or gyro_spec is None:
            return None

        # normaliziramo z istim log_min in log_max kot pri treningu
        acc_spec = scale_log_spectrograms(
            acc_spec, self.log_ranges["log_min_acc"], self.log_ranges["log_max_acc"]
        )
        gyro_spec = scale_log_spectrograms(
            gyro_spec, self.log_ranges["log_min_gyro"], self.log_ranges["log_max_gyro"]
        )

        # Model pričakuje PyTorch tensor oblike:
        # (batch, channels, freq, time)
        # permute - prestavimo osi
        acc_tensor = torch.from_numpy(acc_spec).float().permute(2, 0, 1).unsqueeze(0)
        gyro_tensor = torch.from_numpy(gyro_spec).float().permute(2, 0, 1).unsqueeze(0)

        return acc_tensor, gyro_tensor

    def build_sensor_spectrogram(
        self,
        signal: np.ndarray,
        window_size: int,
    ) -> np.ndarray | None:
        """
        Iz enega senzorskega signala naredi zadnji 2D spektrogramski segment.
        """

        signal = self.prepare_signal(signal)

        # Če signal še ni dovolj dolg za eno FFT okno, počakamo
        if len(signal) < window_size:
            return None

        # 50 % prekrivanje med okni
        step = round(window_size * (1 - IMU_FFT_OVERLAP))

        # obdržimo samo najnovejše vzorce za eno sliko, da slika konča pri "zdaj"
        picture_length = window_size + (self.segment_length - 1) * step
        signal = signal[-picture_length:]

        # Signal razrežemo na manjša okna oblike (window_size, 3)
        windows = window_signal(
            signal,
            window_size=window_size,
            step=step,
        )

        if windows.size == 0:
            return None

        # Za vsako okno izračunamo spektrogram
        spectrograms = compute_spectrograms(windows)

        if spectrograms.size == 0:
            return None

        # Zaporedne spektrograme združimo v 2D segmente
        grouped = group_spectrograms(
            spectrograms,
            segment_length=self.segment_length,
        )

        if grouped.size == 0:
            return None

        # V realtime prikazu uporabljamo samo zadnji segment
        return grouped[-1]

    def prepare_signal(self, signal: np.ndarray) -> np.ndarray:
        """
        Preveri obliko signala in ga pretvori v float32.
        """

        signal = np.asarray(signal, dtype=np.float32)

        if signal.ndim != 2:
            raise ValueError("Signal mora biti 2D tabela.")

        if signal.shape[1] != IMU_AXES:
            raise ValueError("Signal mora imeti obliko (N, 3).")

        return signal


class MicRealtimePreprocessor:
    """
    Realtime predobdelava za mikrofon.

    Nastavitve morajo bit enake kot pri treningu. Model je naučen na segmentih
    po 186 frame-ov (okoli 3 s), zato tudi realtime vzame enako dolg segment.
    """

    def __init__(
        self,
        log_min: float,
        log_max: float,
        sample_rate: float,
        segment_seconds: float,
        stft_window_seconds: float,
        stft_overlap: float,
        rms_threshold: float,
    ) -> None:
        """
        Shrani parametre predobdelave mikrofona (enake kot pri učenju).

        Args:
            log_min: float - spodnja meja log normalizacije iz treninga
            log_max: float - zgornja meja log normalizacije iz treninga
            sample_rate: float - vzorčevalna frekvenca mikrofona v Hz
            segment_seconds: float - dolžina segmenta v sekundah
            stft_window_seconds: float - dolžina enega STFT okna v sekundah
            stft_overlap: float - prekrivanje STFT oken (npr. 0.5 = 50 %)
            rms_threshold: float - prag glasnosti za zaznavo tišine
        """
        self.log_min = log_min
        self.log_max = log_max

        # Vzorčevalna frekvenca mikrofona, npr. 8000 Hz.
        self.sample_rate = sample_rate

        # Dolžina segmenta v sekundah, npr. 2.992 s.
        self.segment_seconds = segment_seconds

        # Dolžina enega STFT okna, npr. 0.032 s.
        self.stft_window_seconds = stft_window_seconds

        # Prekrivanje STFT oken, npr. 0.5 pomeni 50 %.
        self.stft_overlap = stft_overlap

        # Prag za tišino.
        self.rms_threshold = rms_threshold

        # Iz sekund izračunamo, koliko STFT frame-ov mora imeti en segment.
        self.segment_frames = self.calculate_segment_frames()

    def calculate_segment_frames(self) -> int:
        """
        Izračuna število STFT frame-ov za en mikrofonski segment.

        Primer:
        sample_rate = 8000 Hz
        segment_seconds = 2.992 s
        stft_window_seconds = 0.032 s

        window_samples = 0.032 * 8000 = 256
        hop_samples = 256 * (1 - 0.5) = 128
        segment_samples = 2.992 * 8000 = 23936

        frame_count = floor((23936 - 256) / 128) + 1 = 186
        """

        segment_samples = int(self.segment_seconds * self.sample_rate)
        window_samples = int(self.stft_window_seconds * self.sample_rate)
        hop_samples = int(window_samples * (1.0 - self.stft_overlap))

        if hop_samples <= 0:
            raise ValueError("STFT hop mora biti večji od 0.")

        if segment_samples < window_samples:
            raise ValueError("Mikrofonski segment je krajši od enega STFT okna.")

        return ((segment_samples - window_samples) // hop_samples) + 1

    def process(self, samples: np.ndarray) -> tuple[torch.Tensor | None, float]:
        """
        Pripravi zadnji mikrofonski segment v tensor za model.

        A-law vzorce dekodira, filtrira, preveri glasnost (rms) in jih
        pretvori v normaliziran spektrogram. Pri tišini ali premalo podatkih
        vrne (None, rms).

        Args:
            samples: np.ndarray - surovi A-law (int8) mikrofonski vzorci

        Returns:
            tuple(Tensor | None, float) - pripravljen tensor (ali None) in rms
        """
        raw = np.asarray(samples, dtype=np.int8)
        pcm = alaw_decode_all(raw)
        filtered = bandpass_mic(pcm, self.sample_rate)

        # Če je sig prenizek, predpostavimo, da gre za tišino in ne kličemo modela.
        rms = float(np.sqrt(np.mean(filtered**2)))
        if rms < self.rms_threshold:
            return None, rms

        # Signal razrežemo na kratka STFT okna.
        windows = window_signal_seconds(
            filtered,
            self.sample_rate,
            T_window=self.stft_window_seconds,
            prekrivanje=self.stft_overlap,
        )

        spectrograms = compute_spectrograms_1d(windows)

        # Če še nimamo dovolj frame-ov za cel segment, počakamo.
        if spectrograms.shape[0] < self.segment_frames:
            return None, rms

        # Modelu damo zadnji segment, ker nas v realtime zanima trenutno stanje.
        spec = spectrograms[-self.segment_frames :].T
        spec = np.log10(spec + LOG_EPSILON)
        spec = (spec - self.log_min) / (self.log_max - self.log_min)
        spec = np.clip(spec, 0.0, 1.0)

        tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        return tensor, rms
