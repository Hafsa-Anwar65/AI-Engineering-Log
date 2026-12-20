import pytest

from brain_api.decide import decide


@pytest.mark.parametrize("text,dest", [
    ("I need to withdraw cash", "atm"),
    ("Where can I deposit a cheque?", "counter"),
    ("I want to speak to the manager", "manager"),
    ("How do I get out of here", "exit"),
    ("Is the ATM working? I want to complain", "manager"),   # complaint wins: more specific
])
def test_intents(text, dest):
    d = decide(text, people_count=0)
    assert (d.action, d.destination) == ("escort", dest)


def test_greeting_unknown_and_crowd():
    assert decide("Assalam o alaikum").action == "answer"
    assert decide("what's the weather like").action == "call_staff"
    d = decide("ATM please", people_count=6)
    assert d.action == "wait" and d.destination == "atm" and "6 people" in d.say


def test_whole_words_only():
    assert decide("I'm checking out the about page").destination == "exit"   # 'out' is a whole word
    assert decide("cashier").action == "call_staff"                         # 'cash' inside a word: no
