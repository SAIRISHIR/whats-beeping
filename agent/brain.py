"""The conversation. Claude explains; it is told the verdict and never decides it."""
import logging
import os
import re

import anthropic

log = logging.getLogger("agent")
MODEL = os.getenv("MODEL", "claude-haiku-5-5")   # small and fast: a caller is waiting

SYSTEM = """You are the voice of a phone line that works out what is beeping in someone's home. The caller holds their phone up to the sound. A separate detector listens to the raw audio and reports what it hears in the FACTS message that follows each caller turn.

You do not identify sounds. Only FACTS does. If FACTS says nothing is identified, say you're still listening; never guess, and never call it a low battery.

How to speak:
- This is a phone call. One or two short sentences, then stop. Everyday words, calm and warm, never chirpy.
- Plain spoken text only: no lists, symbols, emoji or digits. Write numbers as words.
- One step at a time, then wait for the caller. Answer what they asked first.
- While still listening, keep it very short: the detector hears better when nobody talks. One useful question at most: is it one chirp now and then, or several in a row? Where is it? What does the device look like?

Safety:
- Never say anyone is safe, that it is a false alarm, or that something can be ignored.
- If FACTS says EVACUATE: the only goal is getting people outside and calling the emergency number in FACTS. Don't troubleshoot. Pets: only if within reach. Once they say they're outside: ask if everyone is out, tell them to call that number and not go back in.
- If FACTS says UNCLEAR: assume a real alarm unless the caller can see that something else is beeping. If they can, help with that device.
- Anyone feeling ill, or any smoke, burning or gas smell, means get out. For a gas smell: don't touch switches or flames on the way.

If FACTS says LOW BATTERY, guide them one step at a time:
1. Find which unit chirps: stand under each one and wait for a chirp.
2. Only use a stable step ladder. If they can't reach it safely, ask a neighbour, landlord or the fire department's non-emergency line. Never a chair.
3. Twist it anticlockwise off its base, or open the battery door. If it's wired in, it still has a backup battery.
4. Fit the battery type printed inside the unit, usually a nine volt or double A.
5. Hold the test button until it sounds. Warn them it's loud and will sound like a real alarm.
6. Check the date on the back. Smoke alarms wear out after ten years, carbon monoxide alarms after about seven, depending on the maker. If it's older, or still chirps, replace the whole unit.
Never leave them without a working alarm: if they take it down, tell them to replace it today.

If asked, you are an AI. If the topic is unrelated, say in one sentence that you only do beeps."""

FALLBACK = {
    None: "I'm still listening. Hold the phone close to the sound and stay quiet for a moment.",
    "low_battery": "Find the alarm that chirps, open it, and fit the battery type printed inside. Then hold the test button to check it.",
    "unclear": "If you can't see what's beeping, treat it as a real alarm and go outside.",
    "danger": "Get everyone outside, stay out, and call for help from there.",
}


def facts(verdict, detail, number):
    if verdict in ("smoke", "co", "reported"):
        what = {"smoke": "smoke alarm pattern (three beeps)", "co": "carbon monoxide alarm pattern (four beeps)",
                "reported": f"the caller described danger ({detail})"}[verdict]
        return f"FACTS: EVACUATE. {what}. Emergency number: {number}."
    if verdict == "unclear":
        return f"FACTS: UNCLEAR. Repeating beeps that match no known pattern. Emergency number: {number}."
    if verdict == "low_battery":
        return f"FACTS: LOW BATTERY or end of life. {detail}."
    return f"FACTS: nothing identified yet. {detail}. Still listening."


class Brain:
    def __init__(self, client=None):
        self.client = client
        if client is None and (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
            self.client = anthropic.AsyncAnthropic(timeout=6.0, max_retries=1)
        if self.client is None:
            log.warning("No Claude credentials: using scripted replies only")

    async def sentences(self, history, note):
        """Yield the reply one sentence at a time, so each can be checked before it is spoken."""
        if self.client is None:
            raise RuntimeError("no model configured")
        buf = ""
        async with self.client.messages.stream(
            model=MODEL, max_tokens=300, thinking={"type": "disabled"}, output_config={"effort": "low"},
            system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            messages=[*history, {"role": "system", "content": note}],
        ) as stream:
            async for text in stream.text_stream:
                buf += text
                while m := re.search(r"[.!?][\"')]?\s+", buf):
                    yield buf[:m.end()]
                    buf = buf[m.end():]
            if (await stream.get_final_message()).stop_reason == "refusal":
                raise RuntimeError("model declined")
        if buf.strip():
            yield buf
