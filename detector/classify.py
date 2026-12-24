"""Turn a list of heard beeps into a verdict.

Pure timing logic, no audio. The safety rule that shapes everything here:
a real alarm must never be reported as a low battery. So "low_battery" needs
positive proof (two isolated chirps, far apart, nothing in between) and
anything that beeps but doesn't fit is "unclear", which callers must treat
as a possible alarm.

Patterns are matched on the time between beep *starts*, not beep length,
because phone noise suppression often cuts sustained tones short.
"""
from dataclasses import dataclass, replace

GROUP_SPLIT = 1.5          # starts further apart than this begin a new group
SMOKE_SPACING = (0.80, 1.25)   # three beeps, ~1.0 s apart
CO_FAST_SPACING = (0.13, 0.35)  # four beeps, ~0.2 s apart
CO_SLOW_SPACING = (0.35, 1.25)  # some units beep four times more slowly
BRIDGE_GAP = 0.22          # holes this short inside a slow beep are codec damage
CHIRP_INTERVAL = (18.0, 75.0)
CHIRP_MAX_LEN = 0.45
CONTINUOUS_LEN = 2.0
UNCLEAR_AFTER = 8.0        # listen at least this long before "unclear"
FREQ_TOLERANCE = 0.015     # a device holds its pitch; a voice doesn't


@dataclass
class Pulse:
    start: float
    end: float
    freq: float
    snr: float = 30.0

    @property
    def length(self):
        return self.end - self.start


@dataclass
class Verdict:
    kind: str        # listening | possible_chirp | low_battery | smoke | co | unclear
    confirmed: bool  # smoke/co: the pattern has been heard at least twice
    reason: str
    freq: float = 0.0

    @property
    def treat_as_danger(self):
        return self.kind in ("smoke", "co", "unclear")


def _same_source(pulses):
    """Keep the pulses that share one pitch: the most and clearest of them."""
    best, weight = [], lambda ps: sum(max(p.snr - 15, 1) for p in ps)
    for p in pulses:
        near = [q for q in pulses if abs(q.freq - p.freq) <= FREQ_TOLERANCE * p.freq]
        if weight(near) > weight(best):
            best = near
    return best


def _groups(pulses):
    groups = []
    for p in pulses:
        if groups and p.start - groups[-1][-1].start <= GROUP_SPLIT:
            groups[-1].append(p)
        else:
            groups.append([p])
    return groups


def _bridge(pulses):
    """Join fragments of slow beeps. Never used to look for the fast CO pattern."""
    out = []
    for p in pulses:
        if out and p.start - out[-1].end <= BRIDGE_GAP:
            out[-1] = replace(out[-1], end=max(p.end, out[-1].end), snr=max(p.snr, out[-1].snr))
        else:
            out.append(p)
    return out


def _pattern(group):
    return _match(group) or _match(_bridge(group))


def _match(group):
    gaps = [b.start - a.start for a, b in zip(group, group[1:])]
    if not gaps:
        return None
    even = max(gaps) <= 1.35 * min(gaps) + 0.03
    fits = lambda r: even and all(r[0] <= g <= r[1] for g in gaps)
    if len(group) == 3 and fits(SMOKE_SPACING):
        return "smoke"
    if len(group) == 4 and (fits(CO_FAST_SPACING) or fits(CO_SLOW_SPACING)):
        return "co"
    return None


def classify(pulses, now, faint=(), sounding=None):
    """pulses: clear beeps in time order. faint: barely audible ones.

    sounding: start time of a beep in progress right now, if any.
    """
    pulses = _same_source(pulses)
    if not pulses:
        return Verdict("listening", False, "no beeps heard yet")
    freq = sorted(p.freq for p in pulses)[len(pulses) // 2]

    if any(p.length >= CONTINUOUS_LEN for p in pulses):
        return Verdict("unclear", False, "long continuous tone", freq)

    groups = _groups(pulses)
    # The newest group may still be growing: three beeps could become four.
    latest = now if sounding is None else sounding
    open_group = latest - groups[-1][-1].start <= GROUP_SPLIT
    done = groups[:-1] if open_group else groups

    counts = {"smoke": 0, "co": 0}
    for g in done:
        kind = _pattern(g)
        if kind:
            counts[kind] += 1
    if counts["smoke"] or counts["co"]:
        # Losing one beep of four can look like three, never the reverse.
        kind = "smoke" if counts["smoke"] > counts["co"] else "co"
        n = counts[kind]
        return Verdict(kind, n >= 2, f"{'three' if kind == 'smoke' else 'four'}-beep pattern heard {n}x", freq)

    chirps = _bridge(pulses)
    if all(len(_bridge(g)) == 1 for g in groups) and all(p.length <= CHIRP_MAX_LEN for p in chirps):
        gaps = [b.start - a.start for a, b in zip(chirps, chirps[1:])]
        hidden = [f for f in faint
                  if abs(f.freq - freq) <= FREQ_TOLERANCE * freq
                  and f.start > chirps[0].start - 6
                  and all(abs(f.start - p.start) > 0.6 for p in chirps)]
        if gaps and all(CHIRP_INTERVAL[0] <= g <= CHIRP_INTERVAL[1] for g in gaps):
            if hidden:
                return Verdict("unclear", False, "chirps with faint beeps between them", freq)
            return Verdict("low_battery", True, f"single chirps {gaps[-1]:.0f} s apart", freq)
        if not gaps and not hidden:
            return Verdict("possible_chirp", False, "one short beep so far, waiting for another", freq)

    if now - pulses[0].start < UNCLEAR_AFTER or len(pulses) < 3:
        return Verdict("listening", False, "beeps heard, working out the pattern", freq)
    return Verdict("unclear", False, "repeating beeps that match no known pattern", freq)
