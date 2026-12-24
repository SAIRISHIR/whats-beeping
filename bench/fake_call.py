"""Place a pretend phone call to a running server, in real time, with simulated alarm audio.

    python -m bench.fake_call co          # smoke | co | co_slow | low_battery | appliance | speech
Start the server first with INSECURE_DEV=1. Prints what the caller would hear.
"""
import argparse
import asyncio
import base64
import time
import uuid

import aiohttp

from .simulate import make_case


async def main(kind, seed, base, say):
    audio, info = make_case(kind, seed)
    print(kind, info)
    sid = f"CA{uuid.uuid4().hex}"
    async with aiohttp.ClientSession() as s, s.ws_connect(base + "/relay") as relay, s.ws_connect(base + "/audio") as media:
        await relay.send_json({"type": "setup", "callSid": sid, "from": "+15550001111"})
        await media.send_json({"event": "start", "start": {"callSid": sid, "customParameters": {"caller": "+15550001111"}}})
        t0 = time.monotonic()

        async def listen():
            async for m in relay:
                d = m.json()
                if d.get("token"):
                    print(f"{time.monotonic() - t0:6.1f}s  {d['token']}", flush=True)
        task = asyncio.create_task(listen())
        for i in range(0, len(audio), 160):
            await asyncio.sleep(max(0, i / 8000 - (time.monotonic() - t0)))
            await media.send_json({"event": "media", "media": {"timestamp": str(i // 8), "payload": base64.b64encode(audio[i:i + 160]).decode()}})
            if say and i == 160 * 50 * 14:
                print(f"{time.monotonic() - t0:6.1f}s  CALLER: {say}")
                await relay.send_json({"type": "prompt", "voicePrompt": say, "last": True})
        await asyncio.sleep(1)
        task.cancel()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--base", default="http://localhost:8080")
    p.add_argument("--say", default="")
    a = p.parse_args()
    asyncio.run(main(a.kind, a.seed, a.base, a.say))
