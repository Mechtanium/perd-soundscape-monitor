"""Soundscape Monitor as a PERD workflow, built on scikit-maad.

The operations compute acoustic biodiversity indices and find sound events in field recordings, for example to follow the soundscape near a facility over time. ``soundscape_indices`` computes 60 alpha indices per segment of a recording. ``find_events`` finds sound events as boxes in the spectrogram and scores them against manual labels beside a simple energy detector. ``reproduce`` repeats the stored index tables of the original. ``clip_indices`` and ``live_levels`` take a stream of samples, and ``describe_recording`` names the bundled recordings. The method itself lives in ``soundscape.py`` and in the package ``maad`` of the original.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowData, WorkflowStreamInput, WorkflowStreamOutput, workflow

#: Rows of soundscape_indices: kind, start s, ACI, NDSI, BI, H, ADI, AEI, LEQt, SNRt, nROI, text.
IndexRow = WorkflowStreamOutput[str, float, float, float, float, float, float, float, float, float, float, str]
#: Rows of find_events: kind, then six numbers, then text.
EventRow = WorkflowStreamOutput[str, float, float, float, float, float, float, str]
#: Rows of reproduce: recording, index, published, reproduced, relative difference.
CheckRow = WorkflowStreamOutput[str, str, float, float, float]

RECORDING_NAMES = ("cold_forest_daylight", "cold_forest_night", "rock_savanna", "tropical_forest_morning", "spinetail")
KEYS = ("ACI", "NDSI", "BI", "H", "ADI", "AEI", "LEQt", "SNRt", "nROI")
BATCH = 65536


def _check(name: str, value: float, low: float, high: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")


def _num(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _json(values: dict) -> str:
    return json.dumps({k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in values.items()})


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive. The thread stops at its next item after a cancel."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task
    finally:
        cancelled.set()


def _settings(gain_db: float, sensitivity_dbv: float, db_threshold: float, n_fft: int, band_split_low_hz: float, band_split_high_hz: float):
    import soundscape as sc

    _check("band_split_low_hz", band_split_low_hz, 100.0, 10000.0)
    _check("band_split_high_hz", band_split_high_hz, 200.0, 20000.0)
    if band_split_high_hz <= band_split_low_hz:
        raise ValueError("band_split_high_hz must lie above band_split_low_hz.")
    s = sc.Settings(
        gain_db=float(gain_db), sensitivity_dbv=float(sensitivity_dbv), db_threshold=float(db_threshold), n_fft=int(n_fft),
        flim_low=(0.0, float(band_split_low_hz)), flim_mid=(float(band_split_low_hz), float(band_split_high_hz)),
        flim_hi=(float(band_split_high_hz), 20000.0),
    )
    s.check()
    return s


def _file_wave(data: WorkflowData) -> Iterator[tuple[str, Any]]:
    """Read a recording from the file manager in batches, in two passes, and yield progress and then the samples.

    The first pass finds the number of samples, the sampling rate and the mean, and the second fills one array of 32-bit floats.
    """
    import numpy as np

    import soundscape as sc

    if not data.is_records:
        raise ValueError(f"{data.name} is one JSON document, and the workflow needs a list of records with time_s and amplitude. tools/to_json.py makes one from a WAV file.")
    columns = set(data.columns)
    if not {"time_s", "amplitude"} <= columns:
        raise ValueError(f"{data.name} needs the fields time_s and amplitude, and it has {', '.join(sorted(columns)) or 'none'}. tools/to_json.py writes them.")
    count = len(data)
    if count < 2:
        raise ValueError(f"{data.name} holds fewer than two samples.")
    if count > sc.MAX_SECONDS * 200_000:
        raise ValueError(f"{data.name} holds {count:,} samples, too many for one call. Split it into parts of at most an hour.")
    wave = np.empty(count, dtype=np.float32)
    first: list[float] = []
    filled = 0
    for batch in data.batches(BATCH, fields=["time_s", "amplitude"]):
        times = [r[0] for r in batch]
        values = []
        for number, (t, a) in enumerate(batch, filled + 1):
            if t is None or a is None:
                raise ValueError(f"Record {number} of {data.name} lacks time_s or amplitude.")
            a = float(a)
            if not math.isfinite(a) or abs(a) > 1.0:
                raise ValueError(f"Record {number} of {data.name} has the amplitude {a}, and amplitudes lie between -1 and 1.")
            values.append(a)
        if len(first) < 50_000:
            first.extend(float(t) for t in times[: 50_000 - len(first)])
        wave[filled : filled + len(values)] = values
        filled += len(values)
        yield "progress", filled / count
    rate = sc.rate_of(np.asarray(first))
    wave = wave[:filled].astype(float)
    wave -= wave.mean()
    sc.check_wave(wave, rate)
    yield "wave", (wave, rate)


def _source(recording: str, data: WorkflowData | None) -> Iterator[tuple[str, Any]]:
    import soundscape as sc

    if data is not None:
        yield "name", data.name
        yield from _file_wave(data)
    else:
        if recording not in RECORDING_NAMES:
            raise ValueError(f"recording must be one of {', '.join(RECORDING_NAMES)}, not {recording!r}.")
        yield "name", recording
        yield "wave", sc.bundled(recording)


def _index_rows(recording: str, data: WorkflowData | None, segment_s: float, settings: Any) -> Iterator[tuple]:
    import numpy as np

    import soundscape as sc

    name, wave, rate = recording, None, 0
    for kind, value in _source(recording, data):
        if kind == "name":
            name = value
        elif kind == "progress":
            yield "status", 0.0, value, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"Reading {name}, {value:.0%}."
        else:
            wave, rate = value
    settings.check(rate)
    parts = list(sc.segments(wave, rate, segment_s))
    yield "status", 0.0, 0.0, float(len(parts)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"Read {name}, {wave.size / rate:.1f} s at {rate} Hz, {len(parts)} segments."
    table = []
    for number, (start, part) in enumerate(parts, 1):
        values = sc.all_indices(part, rate, settings)
        table.append(values)
        yield ("segment", float(start), *(_num(values.get(k)) for k in KEYS), _json(values))
        yield "status", float(start), number / len(parts), float(len(parts)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"Segment {number} of {len(parts)} done."
    names = list(table[0])
    means = {k: float(np.nanmean([row[k] for row in table])) if any(math.isfinite(row[k]) for row in table) else math.nan for k in names}
    yield ("mean", float(len(parts)), *(_num(means.get(k)) for k in KEYS), _json(means))
    default = sc.Settings()
    if data is None and recording in sc.TABLE_RECORDINGS and abs(segment_s - 10.0) < 1e-9 and settings == default:
        ref = sc.reference_tables()
        rows = sc.compare({**ref["temporal"][recording], **ref["spectral"][recording]}, table[0])
        worst = max(rows, key=lambda r: r[3])
        yield ("check", float(len(rows)), worst[3], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
               f"The first segment matches the stored table of the original for {len(rows)} indices, with the largest relative difference {worst[3]:.1e} in {worst[0]}.")


@workflow.output_stream
async def soundscape_indices(
    recording: str = "cold_forest_daylight",
    segment_s: float = 10.0,
    gain_db: float = 42.0,
    sensitivity_dbv: float = -35.0,
    db_threshold: float = 3.0,
    n_fft: int = 1024,
    band_split_low_hz: float = 1000.0,
    band_split_high_hz: float = 6000.0,
    data: WorkflowData = None,
) -> IndexRow:
    """Compute 60 acoustic alpha indices per segment of a recording.

    ``recording`` names a bundled recording, and ``data`` is a recording of the user's from the file manager in its place, as records with ``time_s`` in seconds and ``amplitude`` between -1 and 1. ``gain_db`` and ``sensitivity_dbv`` describe the recorder, and the two band splits divide the spectrum into the low band of man-made noise, the middle band of biological sound and the high band.

    The answers are rows of twelve fields with the kind first.

    - ``("status", start s, done, total, 0, ..., message)``
    - ``("segment", start s, ACI, NDSI, BI, H, ADI, AEI, LEQt, SNRt, nROI, JSON of all 60 indices)``
    - ``("mean", segments, the same nine means, JSON of all means)``
    - ``("check", indices compared, largest relative difference, 0, ..., message)`` for a bundled recording of the stored tables with the default settings
    """
    _check("segment_s", segment_s, 1.0, 600.0)
    _check("gain_db", gain_db, -20.0, 100.0)
    _check("sensitivity_dbv", sensitivity_dbv, -80.0, 0.0)
    _check("db_threshold", db_threshold, 0.5, 30.0)
    settings = _settings(gain_db, sensitivity_dbv, db_threshold, n_fft, band_split_low_hz, band_split_high_hz)
    if data is None and recording not in RECORDING_NAMES:
        raise ValueError(f"recording must be one of {', '.join(RECORDING_NAMES)}, not {recording!r}.")
    async for row in _from_thread(_index_rows(recording, data, float(segment_s), settings)):
        yield row


@workflow.result(soundscape_indices, title="Soundscape indices", columns=12)
def report(run):
    import perdlit as pl

    with pl.cell(1, 1, width=12, height=1):
        pl.text("Acoustic indices per segment, computed with scikit-maad. ACI rises with the variation of sound intensity, NDSI compares biological sound with low-frequency man-made noise, and BI measures the sound energy between 2 and 8 kHz.")
    with pl.cell(1, 2, width=3, height=2):
        pl.metric("Mean ACI", run, field=2, fmt=".1f", where=(0, "mean"))
    with pl.cell(4, 2, width=3, height=2):
        pl.metric("Mean NDSI", run, field=3, fmt=".3f", where=(0, "mean"))
    with pl.cell(7, 2, width=3, height=2):
        pl.metric("Mean BI", run, field=4, fmt=".2f", where=(0, "mean"))
    with pl.cell(10, 2, width=3, height=2):
        pl.metric("Mean LEQt (dB)", run, field=8, fmt=".1f", where=(0, "mean"))
    with pl.cell(1, 4, width=6, height=5):
        pl.line_chart(run, x=1, y=2, where=(0, "segment"), labels=["Start (s)", "ACI"], key="r_aci")
    with pl.cell(7, 4, width=6, height=5):
        pl.line_chart(run, x=1, y=[3, 5, 6, 7], where=(0, "segment"), labels=["Start (s)", "Index"], legend=["NDSI", "H", "ADI", "AEI"], key="r_ent")
    with pl.cell(1, 9, width=12, height=4):
        pl.feed(run, fields=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], where=(0, "segment"), labels=["Start (s)", "ACI", "NDSI", "BI", "H", "ADI", "AEI", "LEQt", "SNRt", "nROI"], key="r_table")
    checks = [row for row in (run.outputs or []) if isinstance(row, (list, tuple)) and row and row[0] == "check"]
    with pl.cell(1, 13, width=12, height=1):
        pl.text(checks[-1][-1] if checks else "The check against the stored tables of the original runs for its four recordings with the default settings.")


def _event_rows(recording: str, data: WorkflowData | None, settings: Any) -> Iterator[tuple]:
    import soundscape as sc

    name, wave, rate = recording, None, 0
    for kind, value in _source(recording, data):
        if kind == "name":
            name = value
        elif kind == "progress":
            yield "status", value, 0.0, 0.0, 0.0, 0.0, 0.0, f"Reading {name}, {value:.0%}."
        else:
            wave, rate = value
    duration = wave.size / rate
    yield "status", 1.0, duration, float(rate), 0.0, 0.0, 0.0, f"Read {name}, {duration:.1f} s at {rate} Hz. Searching the spectrogram."
    events = sc.find_events(wave, rate, settings)
    for e in events:
        yield "event", e.min_t, e.max_t, e.min_f, e.max_f, (e.max_t - e.min_t) * (e.max_f - e.min_f), 0.0, ""
    bench = sc.energy_events(wave, rate, settings)
    for e in bench:
        yield "benchmark", e.min_t, e.max_t, e.min_f, e.max_f, 0.0, 0.0, ""
    labels = sc.labels_of(name, settings.fmin_hz, settings.fmax_hz) if data is None else []
    for e in labels:
        yield "label", e.min_t, e.max_t, e.min_f, e.max_f, 0.0, 0.0, e.label
    if labels:
        for use_frequency, what in ((True, "time and frequency"), (False, "time alone")):
            a = sc.area_score(events, labels, duration, rate / 2, use_frequency)
            b = sc.area_score(bench, labels, duration, rate / 2, use_frequency)
            yield "score", _num(a.precision), _num(a.recall), _num(a.f1), _num(b.precision), _num(b.recall), _num(b.f1), what
    yield "summary", float(len(events)), float(len(bench)), float(len(labels)), duration, float(rate), 0.0, f"{len(events)} events in {name}, {len(bench)} spans of the energy benchmark, {len(labels)} manual labels."


@workflow.output_stream
async def find_events(
    recording: str = "cold_forest_daylight",
    bin_std: float = 8.0,
    bin_per: float = 0.5,
    min_roi: int = 25,
    smooth_std: float = 0.5,
    fmin_hz: float = 0.0,
    fmax_hz: float = 24000.0,
    data: WorkflowData = None,
) -> EventRow:
    """Find sound events as boxes in the spectrogram, and score them against manual labels beside an energy detector.

    The detector of the original removes the median noise per frequency, smooths the spectrogram, applies a double threshold of ``bin_std`` and ``bin_per`` and keeps regions of at least ``min_roi`` pixels between ``fmin_hz`` and ``fmax_hz``. The benchmark marks the time spans where the band energy lies 6 dB over its median. The bundled recordings cold_forest_daylight and spinetail have manual labels.

    - ``("status", fraction read, duration s, rate Hz, 0, 0, 0, message)``
    - ``("event", start s, end s, low Hz, high Hz, area Hz s, 0, "")``
    - ``("benchmark", start s, end s, low Hz, high Hz, 0, 0, "")``
    - ``("label", start s, end s, low Hz, high Hz, 0, 0, label)``
    - ``("score", precision, recall, F1, benchmark precision, benchmark recall, benchmark F1, "time and frequency" or "time alone")``
    - ``("summary", events, benchmark spans, labels, duration s, rate Hz, 0, message)``
    """
    import soundscape as sc

    if data is None and recording not in RECORDING_NAMES:
        raise ValueError(f"recording must be one of {', '.join(RECORDING_NAMES)}, not {recording!r}.")
    settings = sc.EventSettings(bin_std=float(bin_std), bin_per=float(bin_per), min_roi=int(min_roi), smooth_std=float(smooth_std), fmin_hz=float(fmin_hz), fmax_hz=float(fmax_hz))
    settings.check()
    async for row in _from_thread(_event_rows(recording, data, settings)):
        yield row


@workflow.result(find_events, title="Sound events", columns=12)
def events_report(run):
    import perdlit as pl

    with pl.cell(1, 1, width=4, height=2):
        pl.metric("Events found", run, field=1, fmt=".0f", where=(0, "summary"))
    with pl.cell(5, 1, width=4, height=2):
        pl.metric("F1, time and frequency", run, field=3, fmt=".2f", where=[(0, "score"), (7, "time and frequency")])
    with pl.cell(9, 1, width=4, height=2):
        pl.metric("F1 of the energy benchmark", run, field=6, fmt=".2f", where=[(0, "score"), (7, "time and frequency")])
    with pl.cell(1, 3, width=12, height=3):
        pl.feed(run, fields=[7, 1, 2, 3, 4, 5, 6], where=(0, "score"), labels=["Overlap in", "Precision", "Recall", "F1", "Benchmark precision", "Benchmark recall", "Benchmark F1"], key="r_scores", empty="Scores need a recording with manual labels.")
    with pl.cell(1, 6, width=12, height=6):
        pl.feed(run, fields=[1, 2, 3, 4], where=(0, "event"), labels=["Start (s)", "End (s)", "Low (Hz)", "High (Hz)"], key="r_events")


def _check_rows() -> Iterator[tuple]:
    import soundscape as sc
    from maad import sound

    ref = sc.reference_tables()
    for name in sc.TABLE_RECORDINGS:
        wave, rate = sc.bundled(name)
        values = sc.all_indices(sound.trim(wave, rate, 0, 10), rate)
        for kind in ("temporal", "spectral"):
            for index, published, reproduced, rel in sc.compare(ref[kind][name], values):
                yield name, index, published, _num(reproduced), _num(rel)


@workflow.output_stream
async def reproduce() -> CheckRow:
    """Repeat the stored index tables of the original for its four recordings.

    The tables hold 16 temporal and 44 spectral indices of the first 10 s of each recording, made with the settings of the original's test suite. The answers are ``(recording, index, published, reproduced, relative difference)``.
    """
    async for row in _from_thread(_check_rows()):
        yield row


@workflow.result(reproduce, title="Reproduction of the stored tables", columns=12)
def reproduce_report(run):
    import perdlit as pl

    rows = [r for r in (run.outputs or []) if isinstance(r, (list, tuple)) and len(r) == 5]
    worst = max((r[4] for r in rows if isinstance(r[4], float) and math.isfinite(r[4])), default=math.nan)
    with pl.cell(1, 1, width=6, height=2):
        pl.metric("Values compared", len(rows))
    with pl.cell(7, 1, width=6, height=2):
        pl.metric("Largest relative difference", f"{worst:.1e}" if rows else "None yet")
    with pl.cell(1, 3, width=12, height=8):
        pl.feed(run, fields=[0, 1, 2, 3, 4], labels=["Recording", "Index", "Published", "Reproduced", "Relative difference"], limit=240, key="r_rows")


@workflow.input_stream
async def clip_indices(
    samples: WorkflowStreamInput[float, float],
    gain_db: float = 42.0,
    sensitivity_dbv: float = -35.0,
) -> str:
    """The 60 alpha indices of one short clip, from a stream of samples ``(time_s, amplitude)``.

    The amplitude lies between -1 and 1, and the clip may last from 1 s to 10 minutes. The result is JSON text with the sampling rate, the duration and the indices.
    """
    _check("gain_db", gain_db, -20.0, 100.0)
    _check("sensitivity_dbv", sensitivity_dbv, -80.0, 0.0)
    rows: list[tuple[float, float]] = []
    async for item in samples:
        rows.append(tuple(item) if isinstance(item, (list, tuple)) else (math.nan, math.nan))
        if len(rows) > 600 * 200_000:
            raise ValueError("The clip is longer than 10 minutes. Use soundscape_indices with the file instead.")

    def work() -> str:
        import soundscape as sc

        wave, rate = sc.wave_of_records(rows)
        s = sc.Settings(gain_db=float(gain_db), sensitivity_dbv=float(sensitivity_dbv))
        s.check(rate)
        return json.dumps({"rate_hz": rate, "duration_s": wave.size / rate, "indices": json.loads(_json(sc.all_indices(wave, rate, s)))})

    return await asyncio.to_thread(work)


@workflow.bi_di
async def live_levels(
    samples: WorkflowStreamInput[float, float],
    window_s: float = 1.0,
    gain_db: float = 42.0,
    sensitivity_dbv: float = -35.0,
) -> WorkflowStreamOutput[float, float, float, float]:
    """Sound level and temporal indices of live samples ``(time_s, amplitude)``, window by window.

    The answers are ``(window start s, LEQt dB, temporal entropy Ht, peak level dBFS)`` for windows of ``window_s`` seconds, for surveillance of the noise of a running plant.
    """
    _check("window_s", window_s, 0.1, 60.0)
    _check("gain_db", gain_db, -20.0, 100.0)
    _check("sensitivity_dbv", sensitivity_dbv, -80.0, 0.0)
    import numpy as np

    from maad import features

    buffer: list[float] = []
    times: list[float] = []
    rate = 0
    async for item in samples:
        t, a = (float(v) for v in item)
        if not (math.isfinite(t) and math.isfinite(a)) or abs(a) > 1.0:
            raise ValueError(f"The sample at {t} s has the amplitude {a}, and amplitudes lie between -1 and 1.")
        times.append(t)
        buffer.append(a)
        if not rate and len(times) >= 64:
            import soundscape as sc

            rate = sc.rate_of(np.asarray(times))
        if rate and len(buffer) >= int(window_s * rate):
            wave = np.asarray(buffer) - np.mean(buffer)
            leq = await asyncio.to_thread(features.temporal_leq, wave, rate, gain=float(gain_db), sensitivity=float(sensitivity_dbv))
            ht = features.temporal_entropy(wave)
            peak = 20 * math.log10(max(float(np.max(np.abs(buffer))), 1e-12))
            yield times[0], _num(leq), _num(ht), peak
            buffer, times = [], []


@workflow.unary
def describe_recording(recording: str = "cold_forest_daylight") -> str:
    """The sampling rate, the duration and the number of manual labels of a bundled recording, as JSON text."""
    if recording not in RECORDING_NAMES:
        raise ValueError(f"recording must be one of {', '.join(RECORDING_NAMES)}, not {recording!r}.")
    import soundscape as sc

    wave, rate = sc.bundled(recording)
    return json.dumps({"recording": recording, "rate_hz": rate, "duration_s": round(wave.size / rate, 3), "labels": len(sc.labels_of(recording))})
