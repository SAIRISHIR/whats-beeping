"""One phone call: joins what the detector hears with what the caller says."""
import asyncio
import logging
import time

import numpy as np

from detector import BeepDetector
from detector.core import MULAW

from .brain import FALLBACK, facts
from .safety import EVACUATE, RANK, alarm_line, check_sentence, emergency_number, reported_danger

log = logging.getLogger("agent")
GREETING = ("Hi, I'm an AI that works out what's beeping. Point your phone at the sound, "
            "and I'll listen. If you see smoke or feel sick, get out first.")
CHARS_PER_SECOND = 15      # rough speaking rate, to know when we've gone quiet
FIRST_REPLY_TIMEOUT = 4.0
MAX_SECONDS = 600


class Call:
    def __init__(self, sid, caller, brain, clock=time.monotonic, publish=lambda event: None):
        self.sid, self.brain, self.clock, self.publish = sid, brain, clock, publish
        self.number = emergency_number(caller)
        self.detector = BeepDetector()
        self.verdict, self.detail = None, "No beeps heard"
        self.history = [{"role": "user", "content": "(call connected)"}, {"role": "assistant", "content": GREETING}]
        self.started = clock()
        self.quiet_from = self.started + len(GREETING) / CHARS_PER_SECOND
        self.last_heard = self.started
        self.audio_seen = False
        self.nudges = 0
        self.send = None            # set while the Conversation Relay socket is open
        self.pending = None         # verdict line not yet delivered: (text, urgent)
        self.reply_task = None
        self.ended = False
        self.events, self.latencies = [], []
        self._levels, self._last_pulse, self._stamp = [], -1.0, None

    def emit(self, type, **data):
        event = {"type": type, "t": round(self.clock() - self.started, 2), **data}
        if type != "level":
            self.events.append(event)
        self.publish(event)

    # ---- speaking ----

    async def _send(self, message):
        if self.send is None:
            return False
        try:
            await self.send(message)
            return True
        except (ConnectionError, RuntimeError):
            self.send = None
            return False

    async def say(self, text, urgent=False):
        """A complete scripted line. Urgent lines cut off current speech and can't be talked over."""
        await self.stop_reply()
        sent = await self._send({"type": "text", "token": text, "last": True,
                                 "interruptible": not urgent, "preemptible": not urgent})
        self._spoke(text, new_turn=True)
        self.history.append({"role": "assistant", "content": text})
        self.emit("agent", text=text, urgent=urgent)
        return sent

    def _spoke(self, text, new_turn=False):
        now = self.clock()
        start = now if new_turn else max(now, self.quiet_from)
        self.quiet_from = start + len(text) / CHARS_PER_SECOND

    async def stop_reply(self):
        task, self.reply_task = self.reply_task, None
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _reply(self, asked_at):
        said, closed = [], False
        try:
            stream = self.brain.sentences(list(self.history), facts(self.verdict, self.detail, self.number))
            try:
                while True:
                    try:
                        sentence = await asyncio.wait_for(anext(stream), FIRST_REPLY_TIMEOUT)
                    except StopAsyncIteration:
                        break
                    allowed = check_sentence(sentence, self.verdict)
                    if allowed != sentence:
                        self.emit("blocked", text=sentence)
                    if allowed in said:
                        continue
                    if not said:
                        self._latency(asked_at)
                    said.append(allowed)
                    await self._send({"type": "text", "token": allowed.rstrip() + " ", "last": False, "preemptible": True})
                    self._spoke(allowed, new_turn=len(said) == 1)
                    if allowed != sentence:
                        break           # don't build on a sentence we refused to say
            except Exception as e:      # a dead model must never mean a dead line
                log.warning("reply failed: %s: %s", type(e).__name__, e)
            finally:
                await stream.aclose()
            if not said:
                key = "danger" if self.verdict in EVACUATE else self.verdict
                self.emit("fallback")
                said.append(FALLBACK[key])
                self._spoke(said[0], new_turn=True)
                closed = await self._send({"type": "text", "token": said[0], "last": True, "preemptible": True})
        finally:
            if said:
                if not closed:
                    await self._send({"type": "text", "token": "", "last": True})
                text = " ".join(s.strip() for s in said)
                self.history.append({"role": "assistant", "content": text})
                self.emit("agent", text=text, urgent=False)

    def _latency(self, asked_at):
        ms = round((self.clock() - asked_at) * 1000)
        self.latencies.append(ms)
        self.emit("latency", ms=ms)

    # ---- caller speech ----

    async def on_prompt(self, text):
        text = text.strip()
        if not text or self.ended:
            return
        self.last_heard, self.nudges = self.clock(), 0
        await self.stop_reply()
        self.history.append({"role": "user", "content": text})
        self.emit("caller", text=text)
        danger = reported_danger(text)
        if danger and self.verdict not in EVACUATE:
            await self.raise_verdict("reported", danger)
            return
        self.reply_task = asyncio.create_task(self._reply(self.clock()))

    async def on_interrupt(self, heard):
        """Keep only what the caller actually heard."""
        await self.stop_reply()
        self.quiet_from = self.clock()
        last = self.history[-1]
        if last["role"] == "assistant" and heard:
            last["content"] = heard.strip() + "\u2014"
        self.emit("interrupt", text=heard)

    # ---- audio ----

    async def on_audio(self, mulaw, timestamp=None):
        self.audio_seen = True
        if timestamp is not None:
            if self._stamp is not None:
                gap = min(timestamp - self._stamp, 5000)
                if gap >= 40:              # lost packets: keep beep spacing true
                    self.detector.feed_mulaw(b"\xff" * (gap * 8))
            self._stamp = timestamp + len(mulaw) // 8
        self.detector.feed_mulaw(mulaw)
        x = MULAW[np.frombuffer(mulaw, np.uint8)]
        self._levels.append(float(np.abs(x).max()) if len(x) else 0.0)
        if len(self._levels) >= 5:
            self.publish({"type": "level", "t": round(self.detector.time, 2), "v": round(max(self._levels), 3)})
            self._levels.clear()
        for p in self.detector.pulses:
            if p.start > self._last_pulse and p.end < self.detector.time - 0.05:
                self._last_pulse = p.start
                self.emit("beep", start=round(p.start, 2), end=round(p.end, 2), hz=round(p.freq))
        v = self.detector.verdict()
        if v.kind in RANK:
            await self.raise_verdict(v.kind, v.reason)
        elif self.verdict is None:
            self.detail = v.reason.capitalize()

    async def raise_verdict(self, kind, detail):
        """Verdicts only ever get more serious."""
        previous = self.verdict
        if self.ended or RANK[kind] <= RANK.get(previous, 0):
            return
        self.verdict, self.detail, self.nudges = kind, detail, 0
        self.last_heard = self.clock()
        self.emit("verdict", kind=kind, detail=detail)
        log.info("verdict %s after %.1fs (%s)", kind, self.clock() - self.started, detail)
        line, urgent = alarm_line(kind, previous, self.number), kind != "low_battery"
        self.pending = None if await self.say(line, urgent) else (line, urgent)

    # ---- silence ----

    async def tick(self):
        """Called a few times a second. Handles silence and the call limit."""
        now = self.clock()
        if self.ended:
            return
        if self.pending and self.send:
            line, urgent = self.pending
            if await self._send({"type": "text", "token": line, "last": True, "interruptible": not urgent, "preemptible": not urgent}):
                self.pending = None
            self._spoke(line, new_turn=True)
            return
        if now - self.started > MAX_SECONDS:
            self.ended = True
            bye = f"I have to end the call here. Stay outside and call {self.number}." if self.verdict in EVACUATE else \
                "I have to end the call here. Please call back if it's still beeping."
            await self.say(bye)
            await asyncio.sleep(len(bye) / CHARS_PER_SECOND + 1)
            await self._send({"type": "end"})
            return
        if self.reply_task and not self.reply_task.done():
            return
        silent = now - max(self.quiet_from, self.last_heard)
        line = self._nudge(silent)
        if line:
            self.nudges += 1
            await self.say(line)

    def _nudge(self, silent):
        n = self.nudges
        if self.verdict in EVACUATE:
            return ["Are you outside yet?", f"Leave everything and get out. Call {self.number} from outside."][n] if n < 2 and silent > 7 else None
        if self.verdict:
            return "I'm still here. Tell me when you're ready, or what you can see." if n < 1 and silent > 20 else None
        if not self.audio_seen and n == 0 and silent > 4:
            return "I can't pick up the sound itself, so tell me: is it one chirp now and then, or several beeps in a row?"
        if n >= 4 or silent < (12 if n == 0 else 25):
            return None
        if self.detector.pulses:
            return ["I may have caught a chirp. I need one more to be sure, so stay close and keep quiet.",
                    "Still listening for the next one. They can be a minute apart.",
                    "Nothing new yet. Is it one chirp now and then, or several beeps in a row?",
                    "I still can't be sure what it is. If it could be an alarm, don't ignore it."][n]
        return ["I don't hear beeping yet. Hold the phone closer, with the bottom edge facing the sound.",
                "Still nothing. If you're on speaker or headphones, switch them off so I can hear the room.",
                "I still can't hear it. Is it one chirp now and then, or several beeps in a row?",
                "Your phone may be filtering the sound out. If it could be an alarm, don't ignore it."][n]
