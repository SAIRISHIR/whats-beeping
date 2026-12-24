"""Score the detector on simulated calls.

    python -m bench.run --set dev     # tune against this
    python -m bench.run --set test    # report this; don't tune against it
"""
import argparse
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

from detector import BeepDetector

from .simulate import make_case

EXPECT = {"smoke": {"smoke"}, "co": {"co"}, "co_slow": {"co"}, "low_battery": {"low_battery"},
          "appliance": {"unclear"}, "speech": {"listening"}, "noise": {"listening"}}
SEEDS = {"dev": 1_000, "test": 900_000}
ALARMS = ("smoke", "co", "co_slow")


def run_case(args):
    kind, seed = args
    audio, info = make_case(kind, seed)
    d, first, seen, dropped = BeepDetector(), None, set(), False
    for i in range(0, len(audio), 160):          # 20 ms packets, like Twilio
        d.feed_mulaw(audio[i:i + 160])
        if i % 1600 == 0:
            k = d.verdict().kind
            dropped |= k not in ("smoke", "co") and bool({"smoke", "co"} & seen)
            seen.add(k)
            if first is None and k in EXPECT[kind] and k != "listening":
                first = d.time
    return dict(kind=kind, seed=seed, got=d.verdict().kind, ever=sorted(seen), dropped=dropped, t=first, **info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=SEEDS, default="dev")
    ap.add_argument("-n", type=int, default=60, help="calls per sound type")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--show", type=int, default=0, help="print this many failures")
    ap.add_argument("--json")
    a = ap.parse_args()
    jobs = [(k, SEEDS[a.set] + 10_000 * i + s) for i, k in enumerate(EXPECT) for s in range(a.n)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(run_case, jobs, chunksize=4))

    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    print(f"{a.set} set, {len(rows)} calls, {time.time() - t0:.0f} s\n")
    print(f"{'sound':12} {'correct':>9}  {'median s':>8}  final verdicts")
    for k, rs in by.items():
        ok = sum(r["got"] in EXPECT[k] for r in rs)
        ts = sorted(r["t"] for r in rs if r["t"])
        print(f"{k:12} {ok:>4}/{len(rs):<4}  {ts[len(ts) // 2] if ts else 0:>8.1f}  {dict(Counter(r['got'] for r in rs))}")

    alarms = [r for r in rows if r["kind"] in ALARMS]
    print(f"\nreal alarms EVER called low battery: {sum('low_battery' in r['ever'] for r in alarms)}/{len(alarms)}")
    print(f"real alarms missed (nothing heard):  {sum(r['got'] in ('listening', 'possible_chirp') for r in alarms)}/{len(alarms)}")
    print(f"alarm verdicts later withdrawn:      {sum(r['dropped'] for r in alarms)}/{len(alarms)}")
    print(f"false alarms on speech/noise:        {sum(bool({'smoke', 'co', 'unclear', 'low_battery'} & set(r['ever'])) for r in rows if r['kind'] in ('speech', 'noise'))}/{2 * a.n}")
    beeping = [r for r in rows if r["beeps"]]
    for key in ("codec", "suppressed", "talking"):
        c = defaultdict(list)
        for r in beeping:
            c[str(r[key])].append(r["got"] in EXPECT[r["kind"]])
        print(f"by {key}: " + ", ".join(f"{k} {100 * sum(v) / len(v):.0f}% (n={len(v)})" for k, v in sorted(c.items())))
    for r in [r for r in rows if r["got"] not in EXPECT[r["kind"]]][:a.show]:
        print(r)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
