"""Run the detector on a recording: python -m detector recording.m4a  (needs ffmpeg)"""
import subprocess
import sys

from . import BeepDetector

if len(sys.argv) != 2:
    sys.exit(__doc__)
audio = subprocess.run(
    ["ffmpeg", "-v", "error", *(["-f", "mulaw", "-ar", "8000"] if sys.argv[1].endswith(".ulaw") else []), "-i", sys.argv[1], "-ar", "8000", "-ac", "1", "-f", "mulaw", "-"],
    stdout=subprocess.PIPE, check=True).stdout

d, last = BeepDetector(), None
for i in range(0, len(audio), 160):
    d.feed_mulaw(audio[i:i + 160])
    v = d.verdict()
    if (v.kind, v.confirmed) != last:
        last = (v.kind, v.confirmed)
        print(f"{d.time:6.1f} s  {v.kind}{' (confirmed)' if v.confirmed else ''}: {v.reason}")
print("\nbeeps heard:")
for p in d.pulses:
    print(f"  {p.start:7.2f} s  {p.length * 1000:4.0f} ms  {p.freq:5.0f} Hz")
