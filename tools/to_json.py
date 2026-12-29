"""Turn a WAV recording into the JSON that PERD's file manager takes.

    python tools/to_json.py recording.wav                 # writes recording.json
    python tools/to_json.py recording.wav clip.json --seconds 60 --channel right

The result is a list of records with one sample each, ``{"time_s": 0.0000227, "amplitude": -0.0012207}``, where ``time_s`` is the time in seconds from the start and ``amplitude`` the sample between -1 and 1. A minute at 44.1 kHz gives about 2.6 million records and 100 MB, so ``--seconds`` keeps the start of a long recording. The script needs numpy, scipy and the package ``maad`` of this repository.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import soundscape  # noqa: E402


def write_records(wave, rate: int, target: Path) -> int:
    """Write the samples as JSON records and return their number."""
    with target.open("w", encoding="utf-8") as out:
        out.write("[")
        for i, value in enumerate(wave):
            out.write(("," if i else "") + f'\n{{"time_s": {i / rate:.9g}, "amplitude": {float(value):.7g}}}')
        out.write("\n]\n")
    return len(wave)


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path, nargs="?")
    parser.add_argument("--seconds", type=float, default=None, help="Keep this many seconds from the start.")
    parser.add_argument("--channel", choices=["left", "right"], default="left")
    args = parser.parse_args(arguments)
    target = args.target or args.source.with_suffix(".json")
    if target.resolve() == args.source.resolve():
        raise SystemExit("The result needs another name than the source.")
    try:
        wave, rate = soundscape.read_wav(args.source, channel=args.channel)
    except (ValueError, OSError) as error:
        raise SystemExit(f"{args.source}: {error}") from None
    if args.seconds is not None:
        wave = wave[: int(args.seconds * rate)]
    count = write_records(wave, rate, target)
    print(f"{target}: {count:,} records, {count / rate:.1f} s at {rate} Hz")


if __name__ == "__main__":
    main(sys.argv[1:])
