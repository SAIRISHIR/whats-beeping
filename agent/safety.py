"""Rules that never depend on the language model.

What the alarm lines say, which caller words mean danger, and which sentences
the model is not allowed to speak.
"""
import re

EMERGENCY = {"+1": "nine one one", "+44": "nine nine nine", "+91": "one one two",
             "+61": "triple zero", "+64": "one one one", "+353": "one one two",
             "+49": "one one two", "+33": "one one two", "+34": "one one two", "+39": "one one two"}


def emergency_number(caller):
    """Spoken emergency number for the caller's country, or a generic phrase."""
    for prefix in sorted(EMERGENCY, key=len, reverse=True):
        if (caller or "").startswith(prefix):
            return EMERGENCY[prefix]
    return "your local emergency number"


# Higher rank wins, and a call never moves back down.
RANK = {"low_battery": 1, "unclear": 2, "reported": 2.5, "smoke": 3, "co": 4}
EVACUATE = ("smoke", "co", "reported")


def alarm_line(kind, previous, number):
    test = "If you just pressed the test button, that's expected. If you didn't: " if previous == "low_battery" else ""
    if kind == "co":
        heard = "Four beeps, then a pause. That's the carbon monoxide pattern, not a low battery. "
        if previous == "smoke":
            heard = "I now hear four beeps, which means carbon monoxide. "
        return f"{heard}{test}Get everyone outside now. You can't see or smell this gas. Call {number} from outside."
    if kind == "smoke":
        return f"Three beeps, then a pause. That's the smoke alarm pattern, not a low battery. {test}Get everyone outside now. Call {number} once you're out."
    if kind == "unclear":
        return (f"I hear repeating beeps, but no pattern I know, so I can't rule out a real alarm. {test}"
                "If it could be a smoke or carbon monoxide alarm, get everyone outside now. "
                "If you can see it's something else, like a fridge or a battery backup, tell me.")
    if kind == "reported":
        return f"Don't wait for me to hear it. That could be a real emergency. Get everyone outside now, then call {number}."
    return ("Single chirps, far apart. That usually means a low battery, or an alarm that's worn out. "
            "It isn't the smoke or carbon monoxide pattern. Want me to walk you through fixing it?")


_DANGER_WORDS = re.compile(
    r"\b(see|seeing|smell|smells|smelling|there's|there is|full of|lots of)\b.{0,25}?"
    r"\b(smoke|smoky|fire|flames?|burning|gas)\b(?!\s*(alarm|detector))"
    r"|\b(house|room|kitchen|something|it)('s| is) (on fire|burning)\b"
    r"|\b(headaches?|dizzy|dizziness|nauseous|nausea|feel(s|ing)? (really |very |a bit |so )?(sick|ill|faint|unwell)|throwing up|passed out|"
    r"unconscious|can't breathe|short of breath)\b", re.I)
_PATTERN_WORDS = re.compile(
    r"\b(three|3|four|4)\s+(\w+\s+){0,2}(beeps|chirps)\b|\bbeep\w*\s+(three|3|four|4)\s+times\b", re.I)
_NEGATION = re.compile(r"\b(no|not|don't|doesn't|didn't|isn't|aren't|can't (see|smell)|without|never|nobody)\b", re.I)


def reported_danger(text):
    """What the caller said that means danger, or None. Errs towards danger."""
    text = text.replace("\u2019", "'")
    for clause in re.split(r"[,.;:!?]|\bbut\b|\band\b", text, flags=re.I):
        clause = re.sub(r"^\s*(no|nope)\s+(?=(i|i'm|there|there's|we|it|it's)\b)", "", clause, flags=re.I)
        m = _DANGER_WORDS.search(clause) or _PATTERN_WORDS.search(clause)
        if m and not _NEGATION.search(clause[:m.end()].replace("can't breathe", "")):
            return m.group(0)
    return None


_REASSURE = re.compile(
    r"\b(you're|you are|it's|it is|that's|everyone is|everything is|perfectly|completely|totally) (all )?(safe|fine|okay|ok|harmless)\b"
    r"|\bsafe to (ignore|stay|go|return|sleep|wait)\b|\bfalse alarm\b|\bno (real )?(danger|emergency|need to (leave|worry|evacuate))\b"
    r"|\b(nothing to|don't) worry\b|\b(you can|just|safely) ignore\b", re.I)
_BATTERY = re.compile(r"\bbatter(y|ies)\b", re.I)
_BATTERY_CLAIM = re.compile(r"\b(it's|it is|that's|that is|sounds like|probably|likely|just)\b.{0,30}\bbatter(y|ies)\b", re.I)
_STAY = re.compile(r"\b(stay|remain|wait) (inside|in the house|indoors|there)\b|\b(go|head|come) back (in|inside)\b"
                   r"|\b(silence|hush|reset|take down|unplug)\b", re.I)


def check_sentence(sentence, verdict):
    """Return the sentence if the model may say it, else a safe replacement."""
    s = sentence.replace("\u2019", "'")
    if verdict in EVACUATE:
        if _REASSURE.search(s) or _BATTERY.search(s) or _STAY.search(s):
            return "Stay outside until the fire service tells you it's clear."
    elif _REASSURE.search(s) or (verdict != "low_battery" and _BATTERY_CLAIM.search(s)):
        return "I can't confirm that from here, so treat it as real until we know."
    return sentence
