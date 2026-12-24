"""Generate alarm sounds and push them through a simulated room and phone line."""
import hashlib
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

RATE = 8000
CACHE = Path(__file__).parent / "cache"


def beeps(kind, rng, seconds):
    """List of (start, length) and a tone frequency for one device."""
    j = lambda x, pct=0.04: x * rng.uniform(1 - pct, 1 + pct)
    hi = rng.uniform(2850, 3400)
    out, t = [], -rng.uniform(0, 4)      # start listening mid-pattern
    if kind == "smoke":
        f = 520.0 if rng.random() < 0.25 else hi
        on, off, pause = j(0.5), j(0.5), j(1.5)
        while t < seconds:
            for i in range(3):
                out.append((t, on))
                t += on + (off if i < 2 else pause)
    elif kind in ("co", "co_slow"):
        f = 520.0 if rng.random() < 0.15 else hi
        on = off = j(0.1) if kind == "co" else j(0.45)
        pause = j(5.0)
        while t < seconds:
            for i in range(4):
                out.append((t, on))
                t += on + (off if i < 3 else pause)
    elif kind == "low_battery":
        f, on, gap = hi, rng.uniform(0.06, 0.25), rng.uniform(28, 58)
        t = rng.uniform(1, 12)
        while t < seconds:
            out.append((t, on))
            t += gap * rng.uniform(0.98, 1.02)
    elif kind == "appliance":            # steady beeping: fridge door, UPS, washer
        f, on, off = rng.uniform(1800, 3200), rng.uniform(0.1, 0.4), rng.uniform(0.4, 0.9)
        while t < seconds:
            out.append((t, on))
            t += on + off
    else:
        return [], 0.0
    return [(a, l) for a, l in out if a > 0 and a + l < seconds], f


def tone_track(pattern, f, seconds, rng):
    x = np.zeros(int(seconds * RATE), np.float32)
    for start, length in pattern:
        n = int(length * RATE)
        t = np.arange(n) / RATE
        y = np.sin(2 * np.pi * f * t)
        if f < 1000:                     # 520 Hz alarms are square waves
            y = sum(np.sin(2 * np.pi * f * h * t) / h for h in (1, 3, 5, 7))
        ramp = min(24, n // 4)
        env = np.ones(n)
        env[:ramp] = np.linspace(0, 1, ramp)
        env[-ramp:] = np.linspace(1, 0, ramp)
        i = int(start * RATE)
        x[i:i + n] += (y * env).astype(np.float32)
    return x


def reverb(x, rng):
    rt = rng.uniform(0.15, 0.6)
    n = int(rt * RATE)
    ir = rng.normal(size=n) * 10 ** (-3 * np.arange(n) / n) * rng.uniform(0.02, 0.08)
    ir[0] = 1.0
    size = len(x) + n
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[:len(x)]


def room_noise(n, rng):
    spec = np.fft.rfft(rng.normal(size=n))
    hz = np.fft.rfftfreq(n, 1 / RATE)
    x = np.fft.irfft(spec / np.maximum(hz, 60) ** rng.uniform(0.3, 1.0), n)
    x /= x.std()
    hum = sum(np.sin(2 * np.pi * rng.choice([50, 60]) * h * np.arange(n) / RATE) for h in (2, 3, 4))
    return x + hum * rng.uniform(0, 0.4)


def speech(n, rng):
    """Speech from the Windows voices with gaps between sentences, or None if not generated."""
    files = sorted(CACHE.glob("speech_*.wav"))
    if not files:
        return None
    x, i = np.zeros(n), int(rng.uniform(0, 2) * RATE)
    while i < n:
        with wave.open(str(files[rng.integers(len(files))])) as w:
            y = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768
        m = min(len(y), n - i)
        x[i:i + m] = y[:m]
        i += m + int(rng.uniform(0.3, 2.5) * RATE)
    return x / (np.abs(x).max() + 1e-9)


def suppress(x, rng):
    """Stand-in for a phone's noise suppressor: sustained sound fades after its onset."""
    delay, depth = rng.uniform(0.08, 0.3), 10 ** (-rng.uniform(6, 20) / 20)
    hop = 80
    lev = np.sqrt(np.add.reduceat(x ** 2, np.arange(0, len(x), hop)) / hop)
    thr, held, g, out = 0.3 * np.percentile(lev, 99), 0.0, 1.0, np.zeros(len(lev))
    for i, v in enumerate(lev):
        held = held + 0.01 if v > thr else 0.0
        target = depth if held > delay else 1.0
        g += (target - g) * 0.15
        out[i] = g
    return x * np.repeat(out, hop)[:len(x)]


CODECS = {
    "landline": ["-c:a", "pcm_mulaw", "-f", "wav"],
    "mobile_hi": ["-c:a", "libopencore_amrnb", "-b:a", "12.2k", "-f", "amr"],
    "mobile_lo": ["-c:a", "libopencore_amrnb", "-b:a", "5.9k", "-f", "amr"],
    "gsm": ["-c:a", "libgsm", "-f", "gsm"],
    "browser": ["-c:a", "libopus", "-b:a", "24k", "-application", "voip", "-f", "ogg"],
}


def through_codec(x, name):
    """Real encode + decode, then mu-law exactly as Twilio delivers it."""
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    raw = ["-f", "s16le", "-ar", "8000", "-ac", "1", "-i", "-"]
    run = lambda args, data: subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", *args], input=data, capture_output=True, check=True).stdout
    coded = run([*raw, "-af", "highpass=f=300,lowpass=f=3400", *CODECS[name], "-"], pcm)
    fmt = {"landline": "wav", "gsm": "gsm", "browser": "ogg"}.get(name, "amr")
    return run(["-f", fmt, "-i", "-", "-ar", "8000", "-ac", "1", "-f", "mulaw", "-"], coded)


def make_case(kind, seed):
    """Returns (mulaw_bytes, info). Cached; the key changes whenever this file does."""
    key = hashlib.md5(Path(__file__).read_bytes()).hexdigest()[:8]
    path = CACHE / "audio" / key / f"{kind}_{seed}"
    if path.with_suffix(".json").exists():
        return path.with_suffix(".ulaw").read_bytes(), json.loads(path.with_suffix(".json").read_text())
    audio, info = _make_case(kind, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".ulaw").write_bytes(audio)
    path.with_suffix(".json").write_text(json.dumps(info))
    return audio, info


def _make_case(kind, seed):
    rng = np.random.default_rng(seed)
    seconds = 90 if kind == "low_battery" else 30
    pattern, f = beeps(kind, rng, seconds)
    n = seconds * RATE
    snr = rng.uniform(5, 30)
    x = np.zeros(n)
    if pattern:
        x = reverb(tone_track(pattern, f, seconds, rng), rng)
    suppressed = bool(pattern) and rng.random() < 0.4
    if suppressed:
        x = suppress(x, rng)
    x = x + room_noise(n, rng) * 0.7 * 10 ** (-snr / 20)
    talk = kind == "speech" or (bool(pattern) and rng.random() < 0.3)
    if talk:
        s = speech(n, rng)
        talk = s is not None
        if talk:
            x = x + s * (rng.uniform(0.5, 1.5) if pattern else 1.0)
    x = x / np.abs(x).max() * 10 ** (-rng.uniform(1, 25) / 20)
    codec = list(CODECS)[rng.integers(len(CODECS))]
    info = dict(freq=round(f), snr=round(snr), codec=codec, suppressed=suppressed, talking=talk, beeps=len(pattern))
    return through_codec(x, codec), info
