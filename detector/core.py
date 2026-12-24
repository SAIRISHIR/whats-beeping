"""Streaming beep detector for phone audio (8 kHz mono).

    d = BeepDetector()
    d.feed_mulaw(base64.b64decode(msg["media"]["payload"]))  # Twilio Media Streams
    d.verdict()
"""
from collections import deque

import numpy as np

from .classify import Pulse, Verdict, classify

RATE = 8000
WIN = 256            # 32 ms
HOP = 80             # 10 ms
STEP = HOP / RATE
HISTORY = 180.0      # seconds of beeps to remember

_u = ~np.arange(256, dtype=np.uint8)
_mag = (((_u & 0x0F).astype(np.int32) << 3) + 0x84) << ((_u & 0x70) >> 4)
MULAW = (np.where(_u & 0x80, 0x84 - _mag, _mag - 0x84) / 32768.0).astype(np.float32)

_HANN = np.hanning(WIN).astype(np.float32)
_HZ = RATE / WIN
_bin = lambda hz: int(round(hz / _HZ))


class _Tracker:
    """Joins per-frame tone hits into pulses.

    Echo and codec ripple make one beep look like several, so a new beep only
    counts if the level was well down for a few frames and then jumped back up.
    """
    DROP = 6.0         # dB below the beep's peak that counts as "down"
    RISE = 6.0         # dB jump needed to start a beep
    DOWN_FRAMES = 4    # 40 ms

    def __init__(self, min_snr):
        self.min_snr = min_snr
        self.cur = None
        self.pulses = []
        self._levels = deque([-200.0] * 9, maxlen=9)
        self._ref = None   # (time, freq, peak) of the last beep

    def step(self, t, tone):
        if tone and tone[2] < self.min_snr:
            tone = None
        level = tone[1] if tone else -200.0
        c = self.cur
        if c:
            same = tone and abs(tone[0] - c["f"]) <= 0.04 * c["f"]
            if same and level >= c["peak"] - self.DROP:
                c["last"], c["down"] = t, 0
                c["peak"], c["snr"] = max(c["peak"], level), max(c["snr"], tone[2])
                c["fs"].append(tone[0])
                c["f"] = float(np.median(c["fs"][-15:]))
            else:
                c["down"] += 1
                if c["down"] >= self.DOWN_FRAMES:
                    self._close()
        elif tone and level >= min(self._levels) + self.RISE and not self._echo(t, tone):
            self.cur = dict(start=t, last=t, f=tone[0], fs=[tone[0]], peak=level, snr=tone[2], down=0)
        self._levels.append(level)

    def _echo(self, t, tone):
        """Much quieter than a same-pitch beep that has only just ended."""
        if not self._ref:
            return False
        end, f, peak = self._ref
        return t - end < 0.6 and abs(tone[0] - f) <= 0.04 * f and tone[1] < peak - 10

    def _close(self):
        c, self.cur = self.cur, None
        fs = np.array(c["fs"])
        length = c["last"] - c["start"] + STEP
        steady = np.mean(np.abs(fs - np.median(fs)) <= 0.015 * np.median(fs)) >= 0.75
        if length >= 0.04 and steady:
            f = float(np.median(fs))
            self._ref = (c["last"], f, c["peak"])
            self.pulses.append(Pulse(c["start"], c["start"] + length, f, c["snr"]))

    def trim(self, t):
        while self.pulses and self.pulses[0].start < t - HISTORY:
            self.pulses.pop(0)

    def all(self):
        c = self.cur
        if c and c["last"] - c["start"] >= 0.6:   # long tone still sounding
            return self.pulses + [Pulse(c["start"], c["last"], c["f"], c["snr"])]
        return list(self.pulses)


class BeepDetector:
    CLEAR_DB = 13.0
    FAINT_DB = 8.0

    def __init__(self):
        self._buf = np.zeros(0, np.float32)
        self.time = 0.0
        self._recent = np.zeros((30, WIN // 2 + 1), np.float32)  # 3 s, one row per 100 ms
        self._n = 0
        self._floor = np.full(WIN // 2 + 1, 1e-6, np.float32)
        self._clear = _Tracker(self.CLEAR_DB)
        self._faint = _Tracker(self.FAINT_DB)

    @property
    def pulses(self):
        return self._clear.all()

    def feed_mulaw(self, data: bytes):
        self.feed(MULAW[np.frombuffer(data, np.uint8)])

    def feed(self, samples):
        """samples: float array in -1..1 at 8 kHz, any length."""
        self._buf = np.concatenate([self._buf, np.asarray(samples, np.float32)])
        while len(self._buf) >= WIN:
            self._frame(self._buf[:WIN])
            self._buf = self._buf[HOP:]

    def _frame(self, x):
        p = np.abs(np.fft.rfft(x * _HANN)) ** 2
        tone = self._tone(p)
        self._clear.step(self.time, tone)
        self._faint.step(self.time, tone)
        if self._n % 10 == 0:
            row = self._n // 10
            self._recent[row % 30] = p
            seen = min(row + 1, 30)
            rank = int(0.35 * (seen - 1))
            # Low percentile, so beeps don't raise their own noise floor.
            self._floor = np.partition(self._recent[:seen], rank, axis=0)[rank] + 1e-6
            self._clear.trim(self.time)
            self._faint.trim(self.time)
        self._n += 1
        self.time += STEP

    def _tone(self, p):
        """Strongest steady tone in this frame as (hz, level_db, snr_db), or None."""
        s = np.maximum(p - 2 * self._floor, 0)
        best = None
        # High beeps are judged only against other high sound, so a caller
        # talking over the alarm doesn't hide it. Low alarms are 520 Hz square
        # waves: their odd harmonics count, and must be there, which speech fails.
        for lo, hi, base, harmonics in ((2000, 3800, 1800, ()), (480, 570, 300, (3, 5))):
            a, b = _bin(lo), _bin(hi)
            k = a + int(np.argmax(s[a:b + 1]))
            if p[k] < p[k - 1] or p[k] < p[k + 1]:
                continue               # edge of something outside the range, not a peak
            e = s[k - 2:k + 3].sum()
            tone, floor = e, self._floor[k - 2:k + 3].sum()
            for h in harmonics:
                if k * h + 3 < len(s):
                    tone += s[k * h - 3:k * h + 4].sum()
            if harmonics and s[k * 3 - 2:k * 3 + 3].sum() < 0.01 * e:
                continue
            total = s[_bin(base):_bin(3900)].sum()
            if e < 1e-4 or tone < 0.7 * total:
                continue
            snr = 10 * np.log10(e / floor)
            y0, y1, y2 = np.log(p[k - 1:k + 2] + 1e-12)
            d = y0 - 2 * y1 + y2
            hz = (k + (0.5 * (y0 - y2) / d if d else 0)) * _HZ
            if best is None or e > best[3]:
                best = (float(hz), float(10 * np.log10(e)), float(snr), e)
        return best[:3] if best else None

    def verdict(self) -> Verdict:
        cur = self._clear.cur
        return classify(self._clear.all(), self.time, self._faint.all(), sounding=cur and cur["start"])
