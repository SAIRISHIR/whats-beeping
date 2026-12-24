import numpy as np
import pytest

from bench.simulate import RATE, tone_track
from detector import BeepDetector, Pulse, classify
from detector.core import MULAW

F = 3100


def pulses(*starts, length=0.1, freq=F):
    return [Pulse(s, s + length, freq) for s in starts]


def smoke(t=0.0, n=1):
    return [s for i in range(n) for s in (t + 4 * i, t + 4 * i + 1, t + 4 * i + 2)]


def co(t=0.0, n=1):
    return [t + 5.7 * i + 0.2 * k for i in range(n) for k in range(4)]


def kind(p, now, **kw):
    return classify(p, now, **kw).kind


# --- timing rules -----------------------------------------------------------

def test_nothing_heard():
    assert kind([], 10) == "listening"


def test_smoke_then_confirmed():
    v = classify(pulses(*smoke(), length=0.5), 4)
    assert (v.kind, v.confirmed) == ("smoke", False)
    assert classify(pulses(*smoke(n=2), length=0.5), 8).confirmed


def test_smoke_still_found_when_suppressor_shortens_beeps():
    assert kind(pulses(*smoke(), length=0.08), 4) == "smoke"


def test_co():
    assert kind(pulses(*co()), 3) == "co"


def test_waits_for_possible_fourth_beep():
    assert kind(pulses(0, 1, 2, length=0.5), 2.6) == "listening"


def test_low_battery_needs_two_chirps():
    assert kind(pulses(5), 20) == "possible_chirp"
    assert kind(pulses(5, 45), 47) == "low_battery"


@pytest.mark.parametrize("starts", [
    (0, 5.7, 11.4),        # CO alarm with only one beep of four surviving
    (0, 4, 8, 12),         # smoke alarm with one of three surviving
    (0, 0.2, 5.7, 5.9),    # two of four surviving
    (0, 0.2, 0.4, 30),     # partial burst then a lone beep
    (0, 0.7, 1.4, 2.1, 2.8, 3.5),
])
def test_damaged_or_unknown_patterns_are_unclear(starts):
    v = classify(pulses(*starts), 40)
    assert v.kind == "unclear" and v.treat_as_danger


def test_faint_beeps_between_chirps_block_low_battery():
    assert kind(pulses(5, 45), 47, faint=pulses(25)) == "unclear"


def test_continuous_tone_is_unclear():
    assert kind(pulses(1, length=3), 5, sounding=1) == "unclear"


def test_alarm_after_chirps_wins():
    assert kind(pulses(5, 45, *co(60)), 63) == "co"


# --- audio ------------------------------------------------------------------

def listen(starts, length, seconds, freq=F, chunk=160):
    rng = np.random.default_rng(0)
    x = 0.3 * tone_track([(s, length) for s in starts], freq, seconds, rng)
    x += rng.normal(scale=0.003, size=len(x))
    d = BeepDetector()
    for i in range(0, len(x), chunk):
        d.feed(x[i:i + chunk])
    return d


@pytest.mark.parametrize("freq", [520, 2900, 3100, 3375])
def test_smoke_audio(freq):
    assert listen(smoke(1, 2), 0.5, 10, freq).verdict().kind == "smoke"


@pytest.mark.parametrize("freq", [520, 2900, 3100, 3375])
def test_co_audio(freq):
    d = listen(co(1, 2), 0.1, 14, freq)
    assert len(d.pulses) == 8
    assert d.verdict().kind == "co"


def test_low_battery_audio():
    assert listen([4, 44], 0.1, 50).verdict().kind == "low_battery"


def test_packet_size_does_not_matter():
    a, b = listen(co(1, 1), 0.1, 6, chunk=160), listen(co(1, 1), 0.1, 6, chunk=777)
    assert [p.start for p in a.pulses] == [p.start for p in b.pulses]


def test_silence_and_empty_input():
    d = BeepDetector()
    d.feed_mulaw(b"")
    d.feed_mulaw(b"\xff" * RATE)
    assert d.verdict().kind == "listening"


def test_mulaw_table():
    assert MULAW[0xFF] == 0 and MULAW[0x7F] == 0
    assert MULAW[0x80] == pytest.approx(32124 / 32768)
    assert MULAW[0x00] == pytest.approx(-32124 / 32768)


@pytest.mark.parametrize("starts, length, want", [(co(1, 4), 0.1, "co"), (smoke(1, 4), 0.5, "smoke")])
def test_alarm_verdict_never_drops_back(starts, length, want):
    x = 0.3 * tone_track([(s, length) for s in starts], F, 24, None)
    d, kinds = BeepDetector(), []
    for i in range(0, len(x), 160):
        d.feed(x[i:i + 160])
        kinds.append(d.verdict().kind)
    assert set(kinds[kinds.index(want):]) == {want}
