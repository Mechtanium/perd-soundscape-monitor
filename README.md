# Soundscape Monitor

Soundscape Monitor computes acoustic biodiversity indices and finds sound events in field recordings, for example near a well site, a compressor station or a pipeline route. Repeated recordings show changes in biological sound and in man-made noise over time. The workflow is built on [scikit-maad](https://github.com/scikit-maad/scikit-maad) by Juan Sebastián Ulloa, Sylvain Haupert, Juan Felipe Latorre, Thierry Aubin, Jérôme Sueur and the scikit-maad developers, at commit e1727fb, under the BSD 3-Clause licence.

## Method

The indices follow the published procedure of scikit-maad. A recording is split into segments of 10 s by default. The workflow computes 16 temporal indices from the waveform and 44 spectral indices from a spectrogram with a Hann window of 1024 points and half overlap. Examples are the acoustic complexity index ACI, the normalized difference soundscape index NDSI, the bioacoustic index BI, the acoustic diversity and evenness indices ADI and AEI, the equivalent sound level LEQt and the number of regions of interest nROI. The NDSI compares the energy in the band of man-made noise with the energy in the band of biological sound.

$$\mathrm{NDSI} = \frac{B - A}{B + A}$$

where:

- $A$ is the power in the low band, 0 to 1 kHz by default, where engines and pumps dominate
- $B$ is the power in the middle band, 1 to 6 kHz by default, where birds and insects dominate

The event detector of the original removes the median noise in each frequency band of the spectrogram, smooths it, applies a double threshold and keeps connected regions of at least 25 pixels. Its result is a list of boxes in time and frequency.

## Operations

| Operation | Kind | Content |
| --- | --- | --- |
| `soundscape_indices` | output stream | 60 indices per segment of a bundled recording or of the user's file, their means, and a check against the stored tables of the original |
| `find_events` | output stream | Sound events as boxes, the manual labels, and scores against the labels beside the energy benchmark |
| `reproduce` | output stream | The 240 values of the stored index tables of the original, published and reproduced |
| `clip_indices` | input stream | The 60 indices of a short clip, from a stream of samples |
| `live_levels` | two-way stream | The sound level, the temporal entropy and the peak level of live samples, window by window |
| `describe_recording` | unary | The sampling rate, the duration and the number of labels of a bundled recording |

The page runs the first three. A first run needs no file, because five recordings of the original come with the workflow. These are a cold forest by day and by night, a rock savanna, a tropical forest in the morning and the song of a spinetail.

## Your own recordings

PERD's file manager takes JSON. A recording is a list of records with one sample each, with the fields `time_s` (seconds from the start) and `amplitude` (the sample, between -1 and 1).

```json
[{"time_s": 0.0, "amplitude": 0.0012}, {"time_s": 0.0000227, "amplitude": -0.0008}]
```

`tools/to_json.py` makes such a file from a WAV recording, for example `python tools/to_json.py site_a.wav --seconds 60`. A minute at 44.1 kHz gives about 2.6 million records and 100 MB, so short parts work best. The sampling rate must be at least 8 kHz, and the times must be evenly spaced. Set the gain of the recorder and the sensitivity of the microphone in the sidebar, since the levels in dB depend on them. The defaults describe the SM4 recorder of the original, with 42 dB of gain and -35 dBV.

## Evidence

- **Reproduction.** The original stores 16 temporal and 44 spectral indices of the first 10 s of four recordings in `tests/data`. The workflow computes all 240 values again with the settings of the original's tests, and the largest relative difference is $4.5 \times 10^{-14}$, in the mean of the waveform MEANt. scikit-maad 1.5.2 from PyPI gives the same values. The original's spectrogram detector with a wavelet filter also reproduces its stored table of four trill boxes exactly.
- **Benchmark.** The event detector is compared with a simple energy detector, which marks the time spans where the energy of the band lies 6 dB above its median. Both are scored against the manual labels of the original by the area that they share with the labelled boxes, on a grid of 10 ms and 50 Hz.

| Recording | Detector F1 | Benchmark F1 | Detector F1, time alone | Benchmark F1, time alone |
| --- | --- | --- | --- | --- |
| cold_forest_daylight, 160 labels | 0.77 | 0.09 | 0.90 | 0.09 |
| spinetail, 18 labels | 0.58 | 0.42 | 0.89 | 0.68 |

- **Held-out data.** The indices fit nothing to the data. The settings of the event detector come from a gallery example of the original on cold_forest_daylight, so spinetail is the held-out recording, where the margin over the benchmark is smaller. With the band limited to 1 to 12 kHz, the detector loses to the benchmark on spinetail (F1 0.24 against 0.59), so the band matters.
- **Seeds.** Neither method has random initial weights, so the results do not depend on a seed.

## Limits

The indices describe sound and not species. Their link with biodiversity differs between habitats and is debated in the literature, so a change in an index calls for a look at the recordings. Wind, rain and the recorder itself change the indices as well. The labels cover two short recordings, so the scores are a rough guide. No recording near an oil and gas facility has been run through the workflow.

## Data

The recordings, the label files and the index tables come from the repository of scikit-maad, which states no terms for them apart from the BSD 3-Clause licence of the code. The workflow does not download recordings from Xeno-Canto. The stored tables in `tests/data` are pickled NumPy arrays, which the workflow never loads. `reference_indices.json` holds their numbers, read from the pickle stream without running it.

## Files

- `soundscape.py` holds the method and imports without PERD. `workflow.py` holds the operations and `page.py` the page.
- `maad/` is the package of the original, unchanged. It is found first at run time and equals scikit-maad 1.5.2 from PyPI, apart from a fix of the per-bin spectral SNR and the API key of Xeno-Canto.
- `docs/UPSTREAM_README.md`, `docs/UPSTREAM_requirements.txt` and `docs/upstream_tests/` are the README, the requirements and the tests of the original.

## Citation

Ulloa, J. S., Haupert, S., Latorre, J. F., Aubin, T. and Sueur, J. (2021). scikit-maad, an open-source and modular toolbox for quantitative soundscape analysis in Python. Methods in Ecology and Evolution. https://doi.org/10.1111/2041-210X.13711
