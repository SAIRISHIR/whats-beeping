"""Whole-call tests: fake Twilio sockets, real detector, scripted or fake model."""
import asyncio
import base64
import json

import numpy as np
import pytest
from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer
from twilio.request_validator import RequestValidator

from agent.call import Call
from agent.safety import check_sentence, emergency_number, reported_danger
from agent.server import App

RATE = 8000


def ulaw(x):
    x = np.clip(np.asarray(x) * 32768, -32635, 32635).astype(int)
    m = np.abs(x) + 0x84
    e = np.floor(np.log2(m)).astype(int) - 7
    return (~(((x < 0) * 0x80) | (e << 4) | ((m >> (e + 3)) & 15)) & 0xFF).astype(np.uint8).tobytes()


def alarm(seconds, cycle, beeps, hz=3100):
    t = np.arange(int(seconds * RATE)) / RATE
    on = np.zeros(len(t), bool)
    for a, d in beeps:
        on |= ((t % cycle) >= a) & ((t % cycle) < a + d)
    return ulaw(0.3 * np.sin(2 * np.pi * hz * t) * on + np.random.default_rng(1).normal(0, 0.003, len(t)))


SMOKE = dict(cycle=4, beeps=[(0.5, 0.5), (1.5, 0.5), (2.5, 0.5)])
CO = dict(cycle=5.7, beeps=[(0.5, 0.1), (0.7, 0.1), (0.9, 0.1), (1.1, 0.1)])
CHIRP = dict(cycle=30, beeps=[(3, 0.15)])


class FakeBrain:
    def __init__(self, *sentences, delay=0, error=None):
        self.out, self.delay, self.error, self.notes, self.histories = sentences, delay, error, [], []

    async def sentences(self, history, note):
        self.notes.append(note)
        self.histories.append(history)
        for s in self.out:
            await asyncio.sleep(self.delay)
            yield s
        if self.error:
            raise self.error


class Rig:
    """A Call on a fake clock that follows the audio."""
    def __init__(self, brain=None, caller="+15550001111"):
        self.now, self.sent = 0.0, []
        self.call = Call("CA1", caller, brain or FakeBrain("Okay."), clock=lambda: self.now)

        async def send(m):
            self.sent.append(m)
        self.call.send = send

    async def hear(self, audio):
        for i in range(0, len(audio), 160):
            self.now += 0.02
            await self.call.on_audio(audio[i:i + 160])
            if i % 1600 == 0:
                await self.call.tick()

    async def wait(self, seconds):
        for _ in range(int(seconds * 4)):
            self.now += 0.25
            await self.call.tick()

    async def ask(self, text):
        await self.call.on_prompt(text)
        if self.call.reply_task:
            await self.call.reply_task

    @property
    def spoken(self):
        return " ".join(m["token"] for m in self.sent if m["type"] == "text")


@pytest.mark.parametrize("pattern,kind,words", [(SMOKE, "smoke", "smoke alarm pattern"), (CO, "co", "carbon monoxide pattern")])
async def test_alarm_is_announced_once_urgently(pattern, kind, words):
    r = Rig()
    await r.hear(alarm(20, **pattern))
    assert r.call.verdict == kind
    urgent = [m for m in r.sent if m.get("interruptible") is False]
    assert len(urgent) == 1 and words in urgent[0]["token"] and "nine one one" in urgent[0]["token"]
    assert urgent[0]["preemptible"] is False


async def test_low_battery_is_calm_and_waits_for_two_chirps():
    r = Rig()
    await r.hear(alarm(30, **CHIRP))
    assert r.call.verdict is None and "battery" not in r.spoken
    await r.hear(alarm(10, **CHIRP))
    assert r.call.verdict == "low_battery"
    assert "low battery" in r.spoken and "outside now" not in r.spoken


async def test_test_button_after_battery_change():
    r = Rig()
    r.call.verdict = "low_battery"
    await r.hear(alarm(12, **SMOKE))
    assert r.call.verdict == "smoke" and "test button" in r.spoken and "Get everyone outside" in r.spoken


async def test_verdict_never_gets_milder():
    r = Rig()
    await r.call.raise_verdict("co", "x")
    n = len(r.sent)
    for kind in ("smoke", "unclear", "low_battery", "reported"):
        await r.call.raise_verdict(kind, "x")
    assert r.call.verdict == "co" and len(r.sent) == n


async def test_alarm_cuts_off_the_model():
    r = Rig(FakeBrain("One.", "Two.", "Three.", delay=0.05))
    await r.call.on_prompt("hello")
    await asyncio.sleep(0.07)
    await r.call.raise_verdict("smoke", "x")
    await asyncio.sleep(0.2)
    tokens = [m["token"] for m in r.sent]
    assert tokens[0] == "One. " and tokens[1] == "" and "Three beeps" in tokens[2] and len(tokens) == 3


async def test_silence_prompts_then_stops():
    r = Rig()
    await r.hear(alarm(16, 100, []))
    assert "Hold the phone closer" not in r.spoken       # greeting still counts as speech
    await r.hear(alarm(130, 100, []))
    assert "Hold the phone closer" in r.spoken and "safe" not in r.spoken
    assert len(r.sent) == 4


async def test_no_audio_stream_falls_back_to_asking():
    r = Rig()
    await r.wait(16)
    assert "can't pick up the sound" in r.spoken


@pytest.mark.parametrize("error", [RuntimeError("down"), None])
async def test_model_failure_still_answers(error):
    r = Rig(FakeBrain(error=error))
    await r.ask("hello?")
    assert "still listening" in r.spoken and r.sent[-1]["last"]


async def test_slow_model_times_out(monkeypatch):
    monkeypatch.setattr("agent.call.FIRST_REPLY_TIMEOUT", 0.05)
    r = Rig(FakeBrain("late", delay=1))
    await r.ask("hello?")
    assert "still listening" in r.spoken and "late" not in r.spoken


async def test_model_cannot_reassure_during_alarm():
    r = Rig(FakeBrain("It's probably just a low battery.", "You can go back inside."))
    await r.call.raise_verdict("co", "x")
    r.sent.clear()
    await r.ask("is it real?")
    assert "battery" not in r.spoken and "back inside" not in r.spoken and "Stay outside" in r.spoken


async def test_interruption_keeps_only_what_was_heard():
    r = Rig(FakeBrain("Find the unit that chirps.", "Then open it."))
    await r.ask("help")
    await r.call.on_interrupt("Find the unit")
    await r.ask("which one?")
    said = r.call.brain.histories[-1]
    assert said[-2]["content"] == "Find the unit\u2014" and said[-1]["content"] == "which one?"


async def test_model_is_told_the_verdict():
    r = Rig(caller="+919999999999")
    await r.call.raise_verdict("smoke", "x")
    await r.ask("what do I do")
    assert "EVACUATE" in r.call.brain.notes[0] and "one one two" in r.call.brain.notes[0]


async def test_urgent_line_survives_a_dropped_socket():
    r = Rig()
    send, r.call.send = r.call.send, None
    await r.call.raise_verdict("smoke", "x")
    assert not r.sent
    r.call.send = send
    await r.call.tick()
    assert "Get everyone outside" in r.spoken


async def test_lost_packets_do_not_shift_timing():
    r = Rig()
    audio, dropped = alarm(20, **SMOKE), range(150, 170)     # lose 400 ms of silence
    for i in range(0, len(audio), 160):
        if i // 160 not in dropped:
            await r.call.on_audio(audio[i:i + 160], i // 8)
    assert r.call.verdict == "smoke" and abs(r.call.detector.time - 20) < 0.1


@pytest.mark.parametrize("text", ["I smell smoke", "No, I smell smoke", "no I smell something burning", "There's smoke in the kitchen",
                                  "I have a headache", "my wife feels sick", "it's four beeps then a pause", "it beeps three times",
                                  "I can't breathe", "the kitchen is on fire"])
def test_danger_words(text):
    assert reported_danger(text)


@pytest.mark.parametrize("text", ["my smoke alarm is beeping", "there's a smoke alarm on the ceiling", "I don't smell smoke",
                                  "there's no smoke", "I don't have a headache", "it chirps once a minute", "I see a fire alarm",
                                  "nobody feels sick", "yes please"])
def test_not_danger_words(text):
    assert not reported_danger(text)


@pytest.mark.parametrize("verdict,text,ok", [
    (None, "It's probably a low battery.", False), (None, "You're safe.", False), (None, "I'm still listening.", True),
    (None, "What does the battery door look like?", True), ("low_battery", "That's the battery door.", True),
    ("low_battery", "You can ignore it.", False), ("smoke", "Is everyone out?", True), ("smoke", "Press the hush button.", False),
    ("co", "Don\u2019t worry.", False), ("unclear", "Is it the fridge?", True)])
def test_what_the_model_may_say(verdict, text, ok):
    assert (check_sentence(text, verdict) == text) is ok


def test_emergency_numbers():
    assert emergency_number("+447700900000") == "nine nine nine"
    assert emergency_number("client:browser") == "your local emergency number"


# ---- through the real server ----

@pytest.fixture
async def client(monkeypatch):
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test-token")
    monkeypatch.setenv("LIVE_KEY", "test-key")
    monkeypatch.setenv("PUBLIC_HOST", "line.test")
    app = App(FakeBrain("Okay."))
    async with TestClient(TestServer(app.web_app())) as c:
        c.app_state = app
        yield c


def sign(url, params=None):
    return {"X-Twilio-Signature": RequestValidator("test-token").compute_signature(url, params or {})}


async def test_unsigned_requests_are_rejected(client):
    assert (await client.post("/voice", data={"From": "+1"})).status == 403
    for path in ("/audio", "/relay"):
        with pytest.raises(WSServerHandshakeError):
            await client.ws_connect(path)


async def test_signed_voice_request_starts_both_sockets(client):
    form = {"From": "+15550001111", "CallSid": "CA1"}
    r = await client.post("/voice", data=form, headers=sign("https://line.test/voice", form))
    body = await r.text()
    assert r.status == 200 and "wss://line.test/audio" in body and "wss://line.test/relay" in body
    assert body.index("<Start>") < body.index("<ConversationRelay")


async def test_repeat_callers_are_capped(client):
    form = {"From": "+15550001111"}
    for _ in range(26):
        body = await (await client.post("/voice", data=form, headers=sign("https://line.test/voice", form))).text()
    assert "ConversationRelay" not in body and "get everyone outside" in body


async def test_live_view_needs_the_key(client):
    ws = await client.ws_connect("/watch")
    await ws.send_str("wrong")
    await ws.receive()
    assert ws.close_code == 4003


async def test_full_call_over_websockets(client):
    watch = await client.ws_connect("/watch")
    await watch.send_str("test-key")
    await asyncio.sleep(0.05)
    relay = await client.ws_connect("/relay", headers=sign("wss://line.test/relay"))
    await relay.send_json({"type": "setup", "callSid": "CA123456", "from": "+15550001111"})
    audio = await client.ws_connect("/audio", headers=sign("wss://line.test/audio"))
    await audio.send_json({"event": "connected"})
    await audio.send_json({"event": "start", "start": {"callSid": "CA123456", "customParameters": {}}})
    await relay.send_json({"type": "prompt", "voicePrompt": "hello", "last": True})
    assert (await relay.receive_json(timeout=5))["token"] == "Okay. "
    data = alarm(12, **CO)
    for i in range(0, len(data), 160):
        await audio.send_json({"event": "media", "media": {"timestamp": str(i // 8), "payload": base64.b64encode(data[i:i + 160]).decode()}})
    while "carbon monoxide" not in (m := await relay.receive_json(timeout=20)).get("token", ""):
        pass
    assert m["interruptible"] is False
    kinds = set()
    while "verdict" not in kinds:
        kinds.add(json.loads((await watch.receive(timeout=5)).data)["type"])
    assert {"start", "level", "beep"} <= kinds
    await asyncio.gather(relay.close(), audio.close(), watch.close())


async def test_claude_streaming_request_and_sentence_splitting():
    """The real SDK against a local stand-in for the API."""
    import anthropic
    from aiohttp import web

    from agent.brain import Brain
    seen = {}

    async def messages(request):
        seen.update(await request.json())
        r = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await r.prepare(request)
        usage = {"input_tokens": 1, "output_tokens": 1}
        events = [{"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "x", "content": [],
                                                        "stop_reason": None, "stop_sequence": None, "usage": usage}},
                  {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}]
        events += [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}} for t in ("Got it. Is", " it one chirp", "?")]
        events += [{"type": "content_block_stop", "index": 0},
                   {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": usage}, {"type": "message_stop"}]
        for e in events:
            await r.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())
        return r
    app = web.Application()
    app.router.add_post("/v1/messages", messages)
    async with TestServer(app) as server:
        brain = Brain(anthropic.AsyncAnthropic(api_key="test", base_url=str(server.make_url("")).rstrip("/"), max_retries=0))
        out = [s async for s in brain.sentences([{"role": "user", "content": "hi"}], "FACTS: nothing")]
    assert out == ["Got it. ", "Is it one chirp?"]
    assert seen["messages"][-1] == {"role": "system", "content": "FACTS: nothing"} and seen["stream"] is True


async def test_listen_first_mode_hands_over_after_the_verdict(client):
    client.app_state.listen_first = True
    form = {"From": "+15550001111"}
    body = await (await client.post("/voice", data=form, headers=sign("https://line.test/voice", form))).text()
    assert body.index("<Say>") < body.index("<Connect><Stream") < body.index("<ConversationRelay") and "<Start>" not in body
    audio = await client.ws_connect("/audio", headers=sign("wss://line.test/audio"))
    await audio.send_json({"event": "start", "start": {"callSid": "CA9", "customParameters": {}}})
    data = alarm(12, **SMOKE)
    for i in range(0, len(data), 160):
        if audio.closed:
            break
        await audio.send_json({"event": "media", "media": {"timestamp": str(i // 8), "payload": base64.b64encode(data[i:i + 160]).decode()}})
    await audio.receive(timeout=10)
    assert audio.closed
    relay = await client.ws_connect("/relay", headers=sign("wss://line.test/relay"))
    await relay.send_json({"type": "setup", "callSid": "CA9", "from": "+15550001111"})
    m = await relay.receive_json(timeout=5)
    assert "smoke alarm pattern" in m["token"] and m["interruptible"] is False
    await relay.close()


@pytest.mark.parametrize("before", [None, "low_battery", "unclear", "reported", "smoke", "co"])
async def test_reporting_danger_always_gets_an_answer(before):
    r = Rig()
    if before:
        await r.call.raise_verdict(before, "x")
    r.sent.clear()
    await r.ask("wait, I smell smoke")
    assert r.spoken.strip()
    if before in (None, "low_battery", "unclear"):
        assert r.call.verdict == "reported" and "outside now" in r.spoken
