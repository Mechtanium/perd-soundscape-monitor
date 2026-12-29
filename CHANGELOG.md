# Changelog

## 0.1.0

- First version as a PERD workflow, built on scikit-maad by the scikit-maad developers at commit e1727fb.
- `soundscape_indices` computes 60 acoustic indices per segment of a bundled recording or of a recording from the file manager, read in batches.
- `find_events` finds sound events in the spectrogram and scores them against the manual labels of the original beside an energy benchmark.
- `reproduce` repeats the 240 values of the stored index tables of the original.
- `clip_indices` and `live_levels` take streams of samples, and `tools/to_json.py` makes a file for the file manager from a WAV recording.
