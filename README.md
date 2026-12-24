# What's beeping? (working title)

**It's 3 am and something is beeping. Call, hold up your phone, and it tells you what it is and what to do.**

Alarms speak in code. Three beeps and a pause means smoke. Four beeps and a pause means carbon monoxide. One chirp a minute usually means a low battery. Most people don't know the code, and guessing wrong is dangerous. This is a voice agent that listens to the *room*, not just the words, for anyone with a phone: renters, older people living alone, blind and low-vision people, guests in an unfamiliar home.

> A hackathon prototype, not a safety device. If an alarm is sounding or you feel ill, get out first and call emergency services.

## How it works

```mermaid
flowchart LR
  P[Caller's phone] <--> T[Twilio number]
  T -- "Media Streams: raw audio" --> D[Beep detector<br/>signal processing, no AI]
  T <-- "Conversation Relay: speech to text, text to speech, interruptions" --> A[Call agent]
  D -- verdict --> A
  A -- "verdict + conversation" --> C[Claude]
  C -- "reply, one sentence at a time" --> G[Safety check]
  G --> A
  A --> L[Live view]
```

| Part | Used for |
|---|---|
| Twilio **Media Streams** (`<Start><Stream>`) | The caller's raw audio. Speech recognition throws beeps away, so we need the sound itself |
| Twilio **Conversation Relay** | Speech recognition with Deepgram Flux turn-taking, the voice, and interruptions |
| **Claude** (`claude-haiku-5-5` by default, set `MODEL` to change) | The conversation: answering questions and guiding a battery change |

**Code decides, the model explains.**
- The detector names the pattern from pitch and timing. Claude is told the verdict and never makes one.
- Alarm lines are fixed text spoken by code. They cut off whatever is being said and can't be talked over.
- A verdict can only become more serious during a call, never milder.
- Beeps that fit no pattern are treated as a possible real alarm.
- If the caller mentions smoke, burning or feeling ill, the agent says to get out without waiting for the detector.
- Every model sentence is checked before it's spoken. "It's probably just the battery" is blocked unless the detector found one.
- If Claude is slow or down, the caller gets a scripted reply. If the audio stream fails, the agent asks about the pattern instead.

## Results

Simulated calls only, so far. The detector was frozen, then scored on 700 new calls with room echo, noise, speech and real phone codecs.

| Sound | Correct | Typical time to answer |
|---|---|---|
| Smoke alarm | 99/100 | 6 s |
| Carbon monoxide, fast / slow beeps | 92/100, 94/100 | 6 s, 11 s |
| Low battery | 99/100 | 51 s (needs two chirps) |

**No real alarm was called a low battery (0/300)**, and none was missed (0/300). Method and limits: [detector/README.md](detector/README.md).

## Run it

Needs Python 3.12, an upgraded Twilio account with a voice number, and a public HTTPS address.

1. Install: `pip install -r requirements.txt`
2. Set the variables in [.env.example](.env.example) in your shell or your host's settings (the `.env` file itself isn't read).
3. Start: `python -m agent`, or build the [Dockerfile](Dockerfile). [render.yaml](render.yaml) deploys it to Render.
4. In the Twilio Console, accept the Conversation Relay AI terms, then set the number's "A call comes in" webhook to `https://YOUR-HOST/voice` (POST).
5. Open `/` for test sounds and `/live` to watch calls.

Requests without a valid Twilio signature are rejected. Audio and transcripts stay in memory and are dropped about 30 seconds after the call ends, unless you set `RECORD_DIR`.

### Try it without Twilio

Needs `requirements-dev.txt` and ffmpeg (the `speech` sound also needs the Windows script `bench/make_speech.ps1`). Start the server with `INSECURE_DEV=1`, then in a second terminal:

```
python -m bench.fake_call co --say "should I find my shoes first?"
```

### Backup call mode

Set `LISTEN_FIRST=1` if the audio stream and Conversation Relay won't run together on your account. The call then listens first, closes the stream, and hands over to the conversation.

### Tests

```
python -m pytest -q
python -m bench.replies      # 18 awkward questions to the real model, with timing; needs a Claude key
```

## Layout

- `detector/` finds beeps and names the pattern
- `agent/call.py` runs one call: verdicts, turn-taking, silence, failures
- `agent/safety.py` fixed alarm lines, danger words, and what the model may not say
- `agent/brain.py` the Claude prompt and streaming
- `agent/server.py` Twilio webhook and WebSockets
- `bench/` alarm simulator, accuracy benchmark, pretend caller

## License

[MIT](LICENSE)
