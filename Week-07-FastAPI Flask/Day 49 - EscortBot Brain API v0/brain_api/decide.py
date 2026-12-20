"""The brain's decision, v0: plain rules (an LLM replaces this in Weeks 9-11).

Input:  what the visitor said + how many people the robot sees
Output: an action the robot can carry out
"""
import re
from dataclasses import dataclass

# keyword -> destination. Checked in order, so more specific words come first.
INTENTS = [
    ("manager", ["manager", "complaint", "complain", "loan officer"]),
    ("atm", ["atm", "cash", "withdraw", "machine"]),
    ("counter", ["deposit", "cheque", "check", "account", "teller", "counter", "pay", "bill"]),
    ("exit", ["exit", "leave", "out", "door", "bye"]),
]
GREETINGS = ["hello", "hi", "salam", "assalam", "good morning", "good evening"]
CROWDED_AT = 4                      # people in view at which the robot asks the visitor to wait

SAY = {
    "counter": "Please follow me to the counter.",
    "atm": "The ATM is this way, please follow me.",
    "manager": "I'll take you to the manager's desk.",
    "exit": "Thank you for visiting. The exit is this way.",
}


@dataclass
class Decision:
    action: str                     # escort | wait | answer | call_staff
    destination: str | None
    say: str
    intent: str


def words(text: str) -> str:
    return " " + re.sub(r"[^a-z ]", " ", text.lower()) + " "


def find_intent(text: str) -> str | None:
    t = words(text)
    for dest, keys in INTENTS:
        if any(f" {k} " in t for k in keys):
            return dest
    if any(f" {g} " in t for g in GREETINGS):
        return "greeting"
    return None


def decide(text: str, people_count: int = 0) -> Decision:
    intent = find_intent(text)
    if intent is None:
        return Decision("call_staff", None, "Let me call a staff member to help you.", "unknown")
    if intent == "greeting":
        return Decision("answer", None, "Welcome! How can I help you today? I can take you to "
                        "the counter, the ATM, the manager or the exit.", "greeting")
    if people_count >= CROWDED_AT:
        return Decision("wait", intent, f"It's busy right now ({people_count} people). "
                        f"Please wait a moment and I'll take you to the {intent}.", intent)
    return Decision("escort", intent, SAY[intent], intent)
