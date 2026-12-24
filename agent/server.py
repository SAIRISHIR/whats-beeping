"""HTTP and WebSocket server for Twilio.

POST /voice   TwiML: start the raw audio stream, then hand the call to Conversation Relay
GET  /audio   Media Streams socket (caller's raw audio, to the detector)
GET  /relay   Conversation Relay socket (caller's words in, our words out)
GET  /        test sounds       GET /live  live view of a call (needs LIVE_KEY)
"""
import asyncio
import base64
import collections
import hmac
import json
import logging
import os
import time
from pathlib import Path

from aiohttp import WSMsgType, web
from twilio.request_validator import RequestValidator
from twilio.twiml.voice_response import Connect, Start, VoiceResponse

from .brain import Brain
from .call import GREETING, Call
from .safety import emergency_number

log = logging.getLogger("agent")
STATIC = Path(__file__).parent / "static"
MAX_LIVE_CALLS = int(os.getenv("MAX_LIVE_CALLS", "5"))
CALLS_PER_DAY = int(os.getenv("CALLS_PER_DAY", "25"))      # per caller, to protect credit
LISTEN_FIRST_SECONDS = 70
KEEP_AFTER_DROP = 30                                       # seconds to wait for a reconnect


class App:
    def __init__(self, brain=None):
        self.brain = brain or Brain()
        self.calls = {}
        self.sockets = collections.Counter()
        self.watchers = set()
        self.recent = collections.defaultdict(collections.deque)
        self.host = os.getenv("PUBLIC_HOST", "").replace("https://", "").strip("/")
        self.token = os.getenv("TWILIO_AUTH_TOKEN", "")
        self.live_key = os.getenv("LIVE_KEY", "")
        self.insecure = os.getenv("INSECURE_DEV") == "1"
        # Backup if Twilio won't run both sockets at once: listen, close the stream, then talk.
        self.listen_first = os.getenv("LISTEN_FIRST") == "1"
        self.record = os.getenv("RECORD_DIR", "")
        if not self.token and not self.insecure:
            raise SystemExit("Set TWILIO_AUTH_TOKEN (or INSECURE_DEV=1 for local tests only)")

    # ---- security ----

    def signed(self, request, params=None):
        if self.insecure:
            return True
        signature = request.headers.get("X-Twilio-Signature", "")
        host = self.host or request.host
        schemes = ("https",) if request.method == "POST" else ("wss", "https")
        return any(RequestValidator(self.token).validate(f"{s}://{host}{request.path}{end}", params or {}, signature)
                   for s in schemes for end in ("", "/"))

    def allowed(self, caller):
        if len(self.calls) >= MAX_LIVE_CALLS:
            return False
        times, now = self.recent[caller], time.time()
        while times and times[0] < now - 86400:
            times.popleft()
        times.append(now)
        return len(times) <= CALLS_PER_DAY

    # ---- calls ----

    def call(self, sid, caller=""):
        if sid not in self.calls:
            self.calls[sid] = Call(sid, caller, self.brain, publish=lambda e, sid=sid: self.publish(sid, e))
            self.publish(sid, {"type": "start", "t": 0})
        return self.calls[sid]

    def publish(self, sid, event):
        message = json.dumps({**event, "call": sid[-6:]})
        for q in self.watchers:
            if q.qsize() < 500:
                q.put_nowait(message)

    async def release(self, sid):
        """Forget the call once both sockets have stayed closed. Nothing is written to disk."""
        self.sockets[sid] -= 1
        await asyncio.sleep(KEEP_AFTER_DROP)
        if self.sockets[sid] <= 0 and sid in self.calls:
            call = self.calls.pop(sid)
            del self.sockets[sid]
            await call.stop_reply()
            ms = sorted(call.latencies)
            log.info("call done: verdict=%s beeps=%d replies=%d median_reply_ms=%s", call.verdict,
                     sum(e["type"] == "beep" for e in call.events), len(ms), ms[len(ms) // 2] if ms else None)

    # ---- handlers ----

    async def voice(self, request):
        form = dict(await request.post())
        if not self.signed(request, form):
            return web.Response(status=403)
        r = VoiceResponse()
        if not self.allowed(form.get("From", "")):
            r.say("This line is busy right now. If an alarm is sounding, get everyone outside and call emergency services.")
            return web.Response(text=str(r), content_type="text/xml")
        host = self.host or request.host
        if self.listen_first:
            r.say(GREETING)
        fork = Connect() if self.listen_first else Start()
        fork.stream(url=f"wss://{host}/audio").parameter(name="caller", value=form.get("From", ""))
        r.append(fork)
        options = {} if self.listen_first else {"welcome_greeting": GREETING}
        options.update(language="en-US", interrupt_sensitivity="medium",
                       report_input_during_agent_speech="speech", preemptible=True, ignore_backchannel=True, echo_prompt_filtering=True,
                       application_reconnect=True, transcription_provider="Deepgram",
                       speech_model=os.getenv("SPEECH_MODEL", "flux"),
                       hints="chirp,beep,smoke alarm,carbon monoxide,test button,nine volt,double A")
        if os.getenv("VOICE"):
            options["voice"] = os.environ["VOICE"]
        connect = Connect()
        connect.conversation_relay(url=f"wss://{host}/relay", **options)
        r.append(connect)
        return web.Response(text=str(r), content_type="text/xml")

    async def audio(self, request):
        if not self.signed(request):
            return web.Response(status=403)
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        call = sid = recording = None
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                m = json.loads(msg.data)
                if m["event"] == "start":
                    sid = m["start"]["callSid"]
                    call = self.call(sid, m["start"].get("customParameters", {}).get("caller", ""))
                    self.sockets[sid] += 1
                    if self.record:
                        Path(self.record).mkdir(parents=True, exist_ok=True)
                        recording = open(Path(self.record) / f"{time.strftime('%Y%m%d-%H%M%S')}-{sid[-6:]}.ulaw", "wb")
                elif m["event"] == "media" and call:
                    data = base64.b64decode(m["media"]["payload"])
                    if recording:
                        recording.write(data)
                    await call.on_audio(data, int(m["media"]["timestamp"]))
                    if self.listen_first and (call.verdict or call.detector.time > LISTEN_FIRST_SECONDS):
                        call.audio_seen = bool(call.verdict)    # nothing found: ask the caller instead
                        break                                   # Twilio moves on to Conversation Relay
                elif m["event"] == "stop":
                    break
        finally:
            if recording:
                recording.close()
            if sid:
                self.background(self.release(sid))
        return ws

    async def relay(self, request):
        if not self.signed(request):
            return web.Response(status=403)
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        call = sid = ticker = None

        async def send(message):
            await ws.send_str(json.dumps(message))

        async def tick():
            while not ws.closed:
                await asyncio.sleep(0.25)
                await call.tick()
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                m = json.loads(msg.data)
                kind = m.get("type")
                if kind == "setup":
                    sid = m["callSid"]
                    call = self.call(sid, m.get("from", ""))
                    call.number = emergency_number(m.get("from", ""))
                    call.send = send
                    self.sockets[sid] += 1
                    ticker = asyncio.create_task(tick())
                elif call is None:
                    continue
                elif kind == "prompt" and m.get("last", True):
                    await call.on_prompt(m.get("voicePrompt", ""))
                elif kind == "interrupt":
                    await call.on_interrupt(m.get("utteranceUntilInterrupt", ""))
                elif kind == "error":
                    log.error("Conversation Relay: %s", m.get("description"))
        finally:
            if ticker:
                ticker.cancel()
            if call and call.send is send:
                call.send = None
            if sid:
                self.background(self.release(sid))
        return ws

    async def watch(self, request):
        """Live view. The key arrives as the first message, so it never appears in a URL or log."""
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        try:
            key = await ws.receive_str(timeout=10)
        except (asyncio.TimeoutError, TypeError):
            key = ""
        if not self.live_key or not hmac.compare_digest(key.encode(), self.live_key.encode()):
            await ws.close(code=4003, message=b"wrong key")
            return ws
        q = asyncio.Queue()
        for sid, call in self.calls.items():
            for event in [{"type": "start", "t": 0}, *call.events]:
                q.put_nowait(json.dumps({**event, "call": sid[-6:]}))
        self.watchers.add(q)
        closed = asyncio.create_task(ws.receive())
        try:
            while not closed.done():
                item = asyncio.create_task(q.get())
                await asyncio.wait({item, closed}, return_when=asyncio.FIRST_COMPLETED)
                if item.done():
                    await ws.send_str(item.result())
                else:
                    item.cancel()
        except ConnectionError:
            pass
        finally:
            self.watchers.discard(q)
            closed.cancel()
        return ws

    _tasks = set()

    def background(self, coro):
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def web_app(self):
        def page(name):
            async def handler(request):
                return web.FileResponse(STATIC / name)
            return handler

        async def health(request):
            return web.json_response({"ok": True, "calls": len(self.calls)})

        app = web.Application()
        app.add_routes([web.post("/voice", self.voice), web.get("/audio", self.audio), web.get("/relay", self.relay),
                        web.get("/watch", self.watch), web.get("/", page("index.html")), web.get("/live", page("live.html")), web.get("/style.css", page("style.css")),
                        web.get("/health", health)])
        return app


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(App().web_app(), port=int(os.getenv("PORT", "8080")), access_log=None)
