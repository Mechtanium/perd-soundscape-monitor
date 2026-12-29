"""The page of the Soundscape Monitor workflow, with the recording and the settings on the left.

The Indices tab runs ``soundscape_indices`` and shows the acoustic indices per segment. The Events tab runs ``find_events`` and scores the events against manual labels beside an energy benchmark. The Reproduction tab runs ``reproduce`` against the stored tables of the original.
"""

import perdlit as pl

from workflow import RECORDING_NAMES, find_events, reproduce, soundscape_indices

LABELLED = ("cold_forest_daylight", "spinetail")


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.1f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


# --------------------------------------------------------------------- sidebar
data = None
with pl.sidebar:
    pl.header("Recording")
    source = pl.radio("Source", ["Bundled recording", "My file"], key="source")
    recording = "cold_forest_daylight"
    if source == "My file":
        data = pl.get_data(
            "Recording",
            type="json",
            key="recording_file",
            help="A list of records with one sample each, with the fields time_s (seconds from the start) and amplitude (between -1 and 1). tools/to_json.py in the workflow's repository makes one from a WAV file. The sampling rate must be at least 8 kHz.",
        )
    else:
        recording = pl.selectbox(
            "Bundled recording", list(RECORDING_NAMES), key="recording",
            help="Field recordings of the original: a cold forest by day and by night, a rock savanna, a tropical forest in the morning and a spinetail song. cold_forest_daylight and spinetail have manual labels.",
        )
    pl.header("Recorder")
    gain_db = pl.number_input("Gain (dB)", -20.0, 100.0, 42.0, 1.0, key="gain", help="42 dB is the SM4 recorder of the original, 26 dB of preamplifier and 16 dB of gain.")
    sensitivity = pl.number_input("Microphone sensitivity (dBV)", -80.0, 0.0, -35.0, 1.0, key="sensitivity")
    pl.header("Indices")
    segment_s = pl.number_input("Segment length (s)", 1.0, 600.0, 10.0, 1.0, key="segment")
    db_threshold = pl.number_input("Activity threshold (dB)", 0.5, 30.0, 3.0, 0.5, key="threshold")
    low_split = pl.number_input("Upper edge of the man-made band (Hz)", 100.0, 10000.0, 1000.0, 100.0, key="low_split")
    high_split = pl.number_input("Upper edge of the biological band (Hz)", 200.0, 20000.0, 6000.0, 100.0, key="high_split")
    pl.header("Events")
    bin_std = pl.number_input("Mask threshold, standard deviations", 0.5, 50.0, 8.0, 0.5, key="bin_std")
    bin_per = pl.number_input("Mask threshold, low fraction", 0.05, 1.0, 0.5, 0.05, key="bin_per")
    min_roi = pl.number_input("Smallest event (pixels)", 1, 100000, 25, 1, key="min_roi")
    fmin = pl.number_input("Lowest frequency (Hz)", 0.0, 24000.0, 0.0, 100.0, key="fmin")
    fmax = pl.number_input("Highest frequency (Hz)", 100.0, 24000.0, 24000.0, 100.0, key="fmax")

# ------------------------------------------------------------------------ page
pl.title("Soundscape Monitor")
pl.markdown(
    "Acoustic indices summarize a soundscape in single numbers, so that a long series of recordings near a facility can show changes in biological sound and in man-made noise. "
    "The workflow computes the 60 alpha indices of scikit-maad per segment and finds sound events as boxes in the spectrogram."
)
ready = source != "My file" or data is not None
if not ready:
    pl.caption("Choose a file with Recording in the sidebar to begin.")
file_args = {} if data is None else {"data": data}

index_tab, event_tab, check_tab = pl.tabs(["Indices", "Events", "Reproduction"], key="tabs")

with index_tab:
    run = pl.button(
        "Compute the indices",
        callable=soundscape_indices,
        kwargs={
            **file_args, "recording": recording, "segment_s": float(segment_s), "gain_db": float(gain_db),
            "sensitivity_dbv": float(sensitivity), "db_threshold": float(db_threshold),
            "band_split_low_hz": float(low_split), "band_split_high_hz": float(high_split),
        },
        key="indices",
        disabled=not ready,
    )
    run_line(run, "A segment of 10 s takes about one second, so a bundled recording of one or two minutes takes 5 to 15 s.")
    pl.progress(run, field=2, total=None, where=(0, "status"), label=11, key="index_progress")
    a, b, c, d = pl.columns(4)
    a.metric("Mean ACI", run, field=2, fmt=".1f", where=(0, "mean"))
    b.metric("Mean NDSI", run, field=3, fmt=".3f", where=(0, "mean"))
    c.metric("Mean BI", run, field=4, fmt=".2f", where=(0, "mean"))
    d.metric("Mean LEQt (dB)", run, field=8, fmt=".1f", where=(0, "mean"))
    pl.caption("ACI rises with the variation of intensity between frames, typical of bird song. NDSI lies between -1 for man-made noise below 1 kHz and +1 for biological sound in the middle band. BI measures the energy between 2 and 8 kHz above the quietest band.")
    pl.line_chart(run, x=1, y=2, where=(0, "segment"), labels=["Segment start (s)", "ACI"], height=240, key="aci_chart")
    pl.line_chart(
        run, x=1, y=[3, 5, 6, 7], where=(0, "segment"), labels=["Segment start (s)", "Index"],
        legend=["NDSI", "Spectral and temporal entropy H", "ADI", "AEI"], height=260, key="entropy_chart",
    )
    pl.feed(
        run, fields=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], where=(0, "segment"),
        labels=["Start (s)", "ACI", "NDSI", "BI", "H", "ADI", "AEI", "LEQt (dB)", "SNRt (dB)", "nROI"],
        height=240, key="segments", empty="The segments appear as they are computed.",
    )
    pl.feed(run, fields=[11], where=(0, "check"), labels=["Check against the original"], height=80, key="check_line", empty="The check runs for the four recordings of the stored tables with the default settings.")
    pl.caption("All 60 indices of a segment are in the last field of its answer as JSON text.")

with event_tab:
    events = pl.button(
        "Find the events",
        callable=find_events,
        kwargs={
            **file_args, "recording": recording, "bin_std": float(bin_std), "bin_per": float(bin_per),
            "min_roi": int(min_roi), "fmin_hz": float(fmin), "fmax_hz": float(fmax),
        },
        key="events",
        disabled=not ready,
    )
    run_line(events, "About one second for a bundled recording.")
    a, b, c = pl.columns(3)
    a.metric("Events found", events, field=1, fmt=".0f", where=(0, "summary"))
    b.metric("F1 against the labels", events, field=3, fmt=".2f", where=[(0, "score"), (7, "time and frequency")])
    c.metric("F1 of the energy benchmark", events, field=6, fmt=".2f", where=[(0, "score"), (7, "time and frequency")])
    pl.feed(
        events, fields=[7, 1, 2, 3, 4, 5, 6], where=(0, "score"),
        labels=["Overlap in", "Precision", "Recall", "F1", "Benchmark precision", "Benchmark recall", "Benchmark F1"],
        height=120, key="scores", empty="Scores appear for cold_forest_daylight and spinetail, the recordings with manual labels.",
    )
    pl.caption(
        "The scores compare the areas of the boxes with the manual labels on a grid of 10 ms and 50 Hz. The benchmark marks the time spans where the energy of the band lies 6 dB over its median. "
        "With the default settings, the detector reaches an F1 of 0.77 on cold_forest_daylight against 0.09 for the benchmark, and 0.58 on spinetail against 0.42. "
        "The default settings come from the gallery example of the original on cold_forest_daylight, so spinetail is the held-out recording. "
        "In time alone, the scores are 0.90 against 0.09 and 0.89 against 0.68."
    )
    pl.line_chart(events, x=1, y=[3, 4], where=(0, "event"), labels=["Start (s)", "Frequency (Hz)"], legend=["Low edge", "High edge"], height=260, key="event_chart")
    pl.feed(events, fields=[1, 2, 3, 4], where=(0, "event"), labels=["Start (s)", "End (s)", "Low (Hz)", "High (Hz)"], height=240, key="event_rows", empty="The events appear after the search.")

with check_tab:
    pl.markdown("The original stores 16 temporal and 44 spectral indices of the first 10 s of four recordings. This check computes them again with the settings of the original's tests.")
    check = pl.button("Repeat the stored tables", callable=reproduce, key="reproduce")
    run_line(check, "About three seconds.")
    pl.feed(check, fields=[0, 1, 2, 3, 4], labels=["Recording", "Index", "Published", "Reproduced", "Relative difference"], limit=240, height=320, key="check_rows", empty="The 240 values appear here.")
    pl.caption("In the session that built this workflow, all 240 values agreed within a relative difference of 5e-14.")

pl.caption(
    "Method and recordings from scikit-maad by Juan Sebastian Ulloa, Sylvain Haupert and the scikit-maad developers, BSD 3-Clause licence, https://github.com/scikit-maad/scikit-maad. "
    "The indices describe sound. They are not a survey of species, and their meaning for biodiversity varies between habitats."
)
