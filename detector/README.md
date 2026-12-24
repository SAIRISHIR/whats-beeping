# Beep detector

Listens to 8 kHz phone audio and says which alarm pattern it hears. Plain signal processing, no AI model, so the result is repeatable and testable. It uses about 4% of one CPU core per live call on the development PC.

```python
from detector import BeepDetector

d = BeepDetector()                                       # one per call
d.feed_mulaw(base64.b64decode(msg["media"]["payload"]))  # each Twilio Media Streams packet
v = d.verdict()                                          # v.kind, v.confirmed, v.reason, v.treat_as_danger
```

## Verdicts

| `kind` | Heard | What the agent should do |
|---|---|---|
| `listening` | Nothing usable yet | Ask the caller to hold the phone closer. **Never say "you're safe"** |
| `possible_chirp` | One short beep | Keep waiting. Don't announce anything: speech triggers this too |
| `low_battery` | Two or more single chirps, 18-75 s apart | Explain the battery change; if it continues, the unit may be at end of life |
| `smoke` | Three beeps, pause | Get out, then call emergency services |
| `co` | Four beeps, pause | Get out, then call emergency services |
| `unclear` | Repeating beeps that fit nothing | Treat as a possible real alarm |

`confirmed` turns true when an alarm pattern has been heard twice. Act on the first one.

## Results on simulated calls

700 calls generated after the detector was frozen, using different random seeds from the tuning set. Each has random room echo, noise, pitch, volume and starting point; some have a caller talking or simulated noise suppression. All pass through a real codec: AMR, GSM, Opus or mu-law.

| Sound | Correct | Typical time to answer |
|---|---|---|
| Smoke alarm | 99/100 | 6 s |
| CO alarm, fast beeps | 92/100 | 6 s |
| CO alarm, slow beeps | 94/100 | 11 s |
| Low battery | 99/100 | 51 s |
| Other appliance (should be `unclear`) | 86/100 | 9 s |
| Speech only | 81/100 (other 19: `possible_chirp`) | |
| Background noise only | 100/100 | |

| Safety check | Result |
|---|---|
| Real alarm ever called low battery | **0/300** |
| Real alarm not noticed | **0/300** |
| Alarm verdict later withdrawn | 0/300 |
| Alarm, `unclear` or `low_battery` raised by speech or noise | 0/200 |

Of the 15 real alarms not named correctly, 14 were `unclear` and one CO alarm was called smoke. All 15 are still treated as danger.

## Limits

- **No real alarm or real phone call has been tested.** These numbers show the logic works, not that it works in a house.
- The noise suppressor is my own approximation. Real phones may remove beeps entirely. This is the biggest open risk.
- The simulator and detector share assumptions about pitch and timing. Real units that differ will score worse.
- The benchmark's speech is 16 clips from two synthetic voices.
- Beeps between about 570 and 2,000 Hz are ignored to avoid reacting to voices. That caused all 14 appliance misses.
- Low battery takes up to a minute or more, because it needs two chirps. The agent has to fill that time.
- End-of-life chirps can sound the same as low-battery chirps.

## Run it

```powershell
.venv\Scripts\python -m detector my_recording.m4a
```

```powershell
.venv\Scripts\python -m pytest -q
```

```powershell
.venv\Scripts\python -m bench.run --set dev -n 24
```

`bench\make_speech.ps1` creates the speech clips first (Windows only). If you change the detector after looking at `--set test` results, pick new test seeds in `bench/run.py` before quoting a score.
