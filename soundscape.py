"""Acoustic biodiversity indices and sound events of field recordings, with scikit-maad.

The module wraps the published procedure of scikit-maad for alpha acoustic indices and its spectrogram detector of regions of interest. It also holds a simple band-energy detector as the benchmark, a score of detections against manual labels, and readers for WAV files and for the JSON records of PERD's file manager. It imports without PERD.

The settings follow the test suite of scikit-maad at commit e1727fb, which produced the stored index tables in ``tests/data``. These are a gain of 42 dB, a microphone sensitivity of -35 dBV, an FFT of 1024 points with half overlap and the frequency bands 0 to 1 kHz, 1 to 6 kHz and 6 to 20 kHz.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

#: The bundled recordings, with the manual labels where the original has them.
RECORDINGS = {
    "cold_forest_daylight": ("cold_forest_daylight.wav", "cold_forest_daylight_label.txt"),
    "cold_forest_night": ("cold_forest_night.wav", None),
    "rock_savanna": ("rock_savanna.wav", None),
    "tropical_forest_morning": ("tropical_forest_morning.wav", None),
    "spinetail": ("spinetail.wav", "spinetail.txt"),
}

#: The recordings of the stored index tables of the original.
TABLE_RECORDINGS = ("cold_forest_daylight", "cold_forest_night", "rock_savanna", "tropical_forest_morning")

#: The indices shown first on the page, a common choice in soundscape ecology.
KEY_INDICES = ("ACI", "NDSI", "BI", "H", "ADI", "AEI", "LEQt", "SNRt", "nROI")

MIN_RATE = 8000
MAX_SECONDS = 3600.0


@dataclass
class Settings:
    """Settings of the index computation, as in the published procedure.

    ``gain_db`` is the gain of the recorder in dB, ``sensitivity_dbv`` the sensitivity of the microphone in dBV, ``db_threshold`` the level above the background noise in dB for activity and events, ``reject_duration_s`` the shortest temporal event, ``n_fft`` the length of the FFT window, and the three bands in Hz split the spectrum into low, middle and high frequencies.
    """

    gain_db: float = 42.0
    sensitivity_dbv: float = -35.0
    db_threshold: float = 3.0
    reject_duration_s: float = 0.01
    n_fft: int = 1024
    flim_low: tuple[float, float] = (0.0, 1000.0)
    flim_mid: tuple[float, float] = (1000.0, 6000.0)
    flim_hi: tuple[float, float] = (6000.0, 20000.0)
    mask_param1: float = 6.0
    mask_param2: float = 0.5

    def check(self, rate: int | None = None) -> None:
        """Raise ``ValueError`` with the fix for a setting outside its range."""
        if not -20.0 <= self.gain_db <= 100.0:
            raise ValueError(f"gain_db must lie between -20 and 100 dB, not {self.gain_db}.")
        if not -80.0 <= self.sensitivity_dbv <= 0.0:
            raise ValueError(f"sensitivity_dbv must lie between -80 and 0 dBV, not {self.sensitivity_dbv}.")
        if not 0.5 <= self.db_threshold <= 30.0:
            raise ValueError(f"db_threshold must lie between 0.5 and 30 dB, not {self.db_threshold}.")
        if not 0.0 <= self.reject_duration_s <= 1.0:
            raise ValueError(f"reject_duration_s must lie between 0 and 1 s, not {self.reject_duration_s}.")
        if self.n_fft not in (256, 512, 1024, 2048, 4096):
            raise ValueError(f"n_fft must be 256, 512, 1024, 2048 or 4096, not {self.n_fft}.")
        bands = (self.flim_low, self.flim_mid, self.flim_hi)
        if any(len(b) != 2 or not 0 <= b[0] < b[1] for b in bands):
            raise ValueError("The frequency bands need a lower and a higher edge in Hz, with the lower edge first.")
        if rate is not None and self.flim_mid[1] > rate / 2:
            raise ValueError(f"The middle band ends at {self.flim_mid[1]:g} Hz, above half the sampling rate of {rate} Hz. Lower it or use a recording with a higher rate.")


# ------------------------------------------------------------------- audio input
def read_wav(source: str | Path | bytes, channel: str = "left") -> tuple[np.ndarray, int]:
    """A WAV recording as samples between -1 and 1 without their mean, and the sampling rate in Hz.

    ``source`` is a path or the bytes of a WAV file. The scaling and the removal of the mean follow ``maad.sound.load``.
    """
    from maad import sound

    handle = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    try:
        wave, rate = sound.load(handle, channel=channel, detrend=True)
    except ValueError as error:
        raise ValueError(f"The file is no readable WAV recording ({error}).") from None
    wave = np.asarray(wave, dtype=float)
    check_wave(wave, int(rate))
    return wave, int(rate)


def bundled(name: str) -> tuple[np.ndarray, int]:
    """One of the bundled recordings, by its name in :data:`RECORDINGS`."""
    if name not in RECORDINGS:
        raise ValueError(f"recording must be one of {', '.join(RECORDINGS)}, not {name!r}.")
    return read_wav(DATA / RECORDINGS[name][0])


def check_wave(wave: np.ndarray, rate: int) -> None:
    """Raise ``ValueError`` for a recording that the indices cannot use."""
    if rate < MIN_RATE:
        raise ValueError(f"The sampling rate is {rate} Hz, and the indices need at least {MIN_RATE} Hz.")
    if wave.ndim != 1 or wave.size < rate:
        raise ValueError(f"The recording holds {wave.size / max(rate, 1):.2f} s, and the indices need at least one second.")
    if not np.all(np.isfinite(wave)):
        raise ValueError("The recording holds values that are not finite numbers.")


def rate_of(times: np.ndarray) -> int:
    """The sampling rate in Hz from sample times in seconds."""
    steps = np.diff(times)
    if steps.size == 0 or not np.all(steps > 0):
        raise ValueError("The values of time_s must rise from one record to the next.")
    step = float(np.median(steps))
    if np.max(np.abs(steps - step)) > 0.5 * step:
        raise ValueError("The values of time_s must be evenly spaced, one record per sample.")
    return int(round((times.size - 1) / float(times[-1] - times[0])))


def wave_of_records(records: Iterable[Any]) -> tuple[np.ndarray, int]:
    """Samples and the sampling rate from records ``(time_s, amplitude)`` or dicts with these keys.

    The amplitude lies between -1 and 1, as ``tools/to_json.py`` writes it. The mean is removed, as in ``maad.sound.load``.
    """
    times, values = [], []
    for number, record in enumerate(records, 1):
        if isinstance(record, dict):
            record = (record.get("time_s"), record.get("amplitude"))
        try:
            t, a = float(record[0]), float(record[1])
        except (TypeError, ValueError, IndexError):
            raise ValueError(f"Record {number} needs the numbers time_s and amplitude, and it holds {record!r}.") from None
        if not (math.isfinite(t) and math.isfinite(a)):
            raise ValueError(f"Record {number} holds a value that is not a finite number.")
        if abs(a) > 1.0:
            raise ValueError(f"Record {number} has the amplitude {a}, and amplitudes lie between -1 and 1. tools/to_json.py writes them so.")
        times.append(t)
        values.append(a)
        if len(times) > MAX_SECONDS * 200_000:
            raise ValueError("The recording is too long for one call. Split it into parts of at most an hour.")
    if len(times) < 2:
        raise ValueError("The file holds fewer than two samples.")
    rate = rate_of(np.asarray(times[: 200_000]))
    wave = np.asarray(values, dtype=float)
    wave -= wave.mean()
    check_wave(wave, rate)
    return wave, rate


# --------------------------------------------------------------------- indices
def _clean(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def temporal_indices(wave: np.ndarray, rate: int, settings: Settings | None = None) -> dict[str, float]:
    """The 16 temporal alpha indices of ``maad.features.all_temporal_alpha_indices``."""
    from maad import features

    s = settings or Settings()
    table = features.all_temporal_alpha_indices(
        wave, rate, gain=s.gain_db, sensibility=s.sensitivity_dbv, dB_threshold=s.db_threshold, rejectDuration=s.reject_duration_s
    )
    return {str(k): _clean(v) for k, v in table.iloc[0].items()}


def spectral_indices(wave: np.ndarray, rate: int, settings: Settings | None = None) -> dict[str, float]:
    """The 44 spectral alpha indices of ``maad.features.all_spectral_alpha_indices``."""
    from maad import features, sound

    s = settings or Settings()
    s.check(rate)
    hi = (s.flim_hi[0], min(s.flim_hi[1], rate / 2))
    sxx, tn, fn, _ = sound.spectrogram(wave, rate, window="hann", nperseg=s.n_fft, noverlap=s.n_fft // 2)
    table, _ = features.all_spectral_alpha_indices(
        sxx, tn, fn, flim_low=list(s.flim_low), flim_mid=list(s.flim_mid), flim_hi=list(hi), gain=s.gain_db,
        sensitivity=s.sensitivity_dbv, R_compatible="soundecology", mask_param1=s.mask_param1, mask_param2=s.mask_param2,
    )
    return {str(k): _clean(v) for k, v in table.iloc[0].items()}


def all_indices(wave: np.ndarray, rate: int, settings: Settings | None = None) -> dict[str, float]:
    """The 60 alpha indices of one recording or segment, temporal ones first."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {**temporal_indices(wave, rate, settings), **spectral_indices(wave, rate, settings)}


def segments(wave: np.ndarray, rate: int, seconds: float) -> Iterator[tuple[float, np.ndarray]]:
    """Consecutive segments of ``seconds`` with their start in seconds. A last part shorter than half a segment is left out."""
    size = int(round(seconds * rate))
    if size < rate:
        raise ValueError(f"segment_s must be at least 1 s, not {seconds}.")
    for start in range(0, wave.size, size):
        part = wave[start : start + size]
        if part.size >= max(rate, size // 2):
            yield start / rate, part


def reference_tables() -> dict[str, dict[str, dict[str, float]]]:
    """The stored index tables of the original, as JSON made from ``tests/data/indices_*.npy``."""
    return json.loads((ROOT / "reference_indices.json").read_text())


def compare(published: dict[str, float], computed: dict[str, float]) -> list[tuple[str, float, float, float]]:
    """Rows ``(index, published, computed, relative difference)`` for the indices in both."""
    rows = []
    for name, value in published.items():
        if name in computed:
            new = computed[name]
            scale = max(abs(value), 1e-12)
            rows.append((name, float(value), float(new), abs(new - value) / scale))
    return rows


# ---------------------------------------------------------------------- events
@dataclass
class EventSettings:
    """Settings of the spectrogram detector of regions of interest.

    The defaults follow the gallery example ``plot_compare_auto_and_manual_rois_selection.py`` of the original. ``bin_std`` and ``bin_per`` set the double threshold of the mask, ``min_roi`` the smallest region in pixels of the spectrogram, ``smooth_std`` the width of the Gaussian smoothing and ``fmin_hz`` and ``fmax_hz`` the band that is searched.
    """

    n_fft: int = 1024
    bin_std: float = 8.0
    bin_per: float = 0.5
    min_roi: int = 25
    smooth_std: float = 0.5
    fmin_hz: float = 0.0
    fmax_hz: float = 24000.0

    def check(self) -> None:
        if self.n_fft not in (256, 512, 1024, 2048, 4096):
            raise ValueError(f"n_fft must be 256, 512, 1024, 2048 or 4096, not {self.n_fft}.")
        if not 0.5 <= self.bin_std <= 50:
            raise ValueError(f"bin_std must lie between 0.5 and 50, not {self.bin_std}.")
        if not 0.05 <= self.bin_per <= 1.0:
            raise ValueError(f"bin_per must lie between 0.05 and 1, not {self.bin_per}.")
        if not 1 <= self.min_roi <= 100000:
            raise ValueError(f"min_roi must lie between 1 and 100000 pixels, not {self.min_roi}.")
        if not 0 <= self.smooth_std <= 10:
            raise ValueError(f"smooth_std must lie between 0 and 10, not {self.smooth_std}.")
        if not 0 <= self.fmin_hz < self.fmax_hz:
            raise ValueError("fmin_hz must lie below fmax_hz, and both must be zero or more.")


@dataclass
class Event:
    """A sound event as a box in time in seconds and frequency in Hz."""

    min_t: float
    max_t: float
    min_f: float
    max_f: float
    label: str = ""

    def overlaps(self, other: "Event") -> bool:
        return self.min_t < other.max_t and other.min_t < self.max_t and self.min_f < other.max_f and other.min_f < self.max_f


def find_events(wave: np.ndarray, rate: int, settings: EventSettings | None = None) -> list[Event]:
    """Regions of interest of a spectrogram, found as in the gallery example of the original.

    The steps are the spectrogram, the removal of the median noise per frequency, a Gaussian smoothing in dB, a double-threshold mask and the selection of connected regions of at least ``min_roi`` pixels.
    """
    import warnings

    from maad import rois, sound, util

    s = settings or EventSettings()
    s.check()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sxx, tn, fn, _ = sound.spectrogram(wave, rate, nperseg=s.n_fft, noverlap=s.n_fft // 2)
        keep = (fn >= s.fmin_hz) & (fn <= s.fmax_hz)
        if keep.sum() < 3:
            raise ValueError("The frequency band holds fewer than three bins of the spectrogram. Widen it.")
        sxx, fn = sxx[keep], fn[keep]
        clean = sound.median_equalizer(sxx)
        db = util.power2dB(clean)
        if s.smooth_std > 0:
            db = sound.smooth(db, std=s.smooth_std)
        mask = rois.create_mask(im=db, mode_bin="relative", bin_std=s.bin_std, bin_per=s.bin_per, verbose=False, display=False)
        _, table = rois.select_rois(mask, min_roi=s.min_roi, max_roi=None, display=False)
        if len(table) == 0:
            return []
        table = util.format_features(table, tn, fn)
    return [Event(float(r.min_t), float(r.max_t), float(r.min_f), float(r.max_f)) for r in table.itertuples()]


def energy_events(wave: np.ndarray, rate: int, settings: EventSettings | None = None, db_above: float = 6.0, min_s: float = 0.05) -> list[Event]:
    """The benchmark detector: time spans where the band energy rises ``db_above`` dB over its median.

    It spans the whole searched band in frequency, so it can only say when a sound occurs and not where in the spectrum.
    """
    from maad import sound

    s = settings or EventSettings()
    sxx, tn, fn, _ = sound.spectrogram(wave, rate, nperseg=s.n_fft, noverlap=s.n_fft // 2)
    keep = (fn >= s.fmin_hz) & (fn <= s.fmax_hz)
    energy = 10 * np.log10(sxx[keep].sum(axis=0) + 1e-30)
    loud = energy > np.median(energy) + db_above
    events, start = [], None
    dt = float(tn[1] - tn[0]) if tn.size > 1 else 0.0
    for i, flag in enumerate(np.append(loud, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            t0, t1 = float(tn[start]) - dt / 2, float(tn[i - 1]) + dt / 2
            if t1 - t0 >= min_s:
                events.append(Event(max(t0, 0.0), t1, float(fn[keep][0]), float(fn[keep][-1])))
            start = None
    return events


def read_labels(path: str | Path) -> list[Event]:
    """Manual labels from an Audacity label file with spectral selections."""
    from maad import util

    table = util.read_audacity_annot(str(path))
    return [Event(float(r.min_t), float(r.max_t), float(r.min_f), float(r.max_f), str(r.label)) for r in table.itertuples()]


def labels_of(name: str, fmin_hz: float = 0.0, fmax_hz: float = math.inf) -> list[Event]:
    """The manual labels of a bundled recording that touch the searched band, or an empty list."""
    label_file = RECORDINGS.get(name, (None, None))[1]
    if not label_file:
        return []
    return [e for e in read_labels(DATA / label_file) if e.max_f > fmin_hz and e.min_f < fmax_hz]


@dataclass
class Score:
    """Precision, recall and F1 of detections against labels."""

    precision: float
    recall: float
    f1: float
    detections: int
    labels: int
    extra: dict = field(default_factory=dict)


def score(detected: list[Event], labels: list[Event], use_frequency: bool = True) -> Score:
    """Score detections against labels by overlap of their boxes.

    A label counts as found when a detection overlaps it, and a detection counts as right when it overlaps a label. Without ``use_frequency`` the boxes overlap in time alone.
    """

    def hit(a: Event, b: Event) -> bool:
        if use_frequency:
            return a.overlaps(b)
        return a.min_t < b.max_t and b.min_t < a.max_t

    right = sum(any(hit(d, l) for l in labels) for d in detected)
    found = sum(any(hit(l, d) for d in detected) for l in labels)
    p = right / len(detected) if detected else math.nan
    r = found / len(labels) if labels else math.nan
    f1 = 2 * p * r / (p + r) if detected and labels and (p + r) > 0 else math.nan
    return Score(p, r, f1, len(detected), len(labels))


def area_score(detected: list[Event], labels: list[Event], duration_s: float, fmax_hz: float, use_frequency: bool = True, dt: float = 0.01, df: float = 50.0) -> Score:
    """Score detections against labels by the area that they share on a grid of ``dt`` seconds and ``df`` Hz.

    Precision is the shared area over the detected area, and recall the shared area over the labelled area. A detector that marks the whole recording thus gets a low precision. Without ``use_frequency`` the grid has the time axis alone, which suits a detector that cannot place a sound in frequency.
    """
    nt = max(1, int(math.ceil(duration_s / dt)))
    nf = max(1, int(math.ceil(fmax_hz / df))) if use_frequency else 1

    def paint(events: list[Event]) -> np.ndarray:
        grid = np.zeros((nf, nt), dtype=bool)
        for e in events:
            t0, t1 = int(max(e.min_t, 0) / dt), int(math.ceil(min(e.max_t, duration_s) / dt))
            f0, f1 = (int(max(e.min_f, 0) / df), int(math.ceil(min(e.max_f, fmax_hz) / df))) if use_frequency else (0, 1)
            grid[f0:f1, t0:t1] = True
        return grid

    d, l = paint(detected), paint(labels)
    both = float((d & l).sum())
    p = both / d.sum() if d.any() else math.nan
    r = both / l.sum() if l.any() else math.nan
    f1 = 2 * p * r / (p + r) if d.any() and l.any() and (p + r) > 0 else math.nan
    return Score(p, r, f1, len(detected), len(labels))


def as_dict(settings: Any) -> dict:
    """Settings as a plain dict, for a JSON record."""
    return asdict(settings)
