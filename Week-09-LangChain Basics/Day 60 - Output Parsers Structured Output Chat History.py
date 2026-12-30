"""
Day 60 · Output parsers & with_structured_output (Pydantic); chat history

EscortBot can't act on a paragraph: it needs {action, destination, say}. So:

1. Output parsers: text -> string / JSON / a checked Pydantic object
2. What happens when the model returns broken output (and how to retry)
3. with_structured_output: the provider fills my Pydantic schema directly (needs a real key)
4. Chat history per visitor: RunnableWithMessageHistory + trimming old messages

    python "Day 60 - Output Parsers Structured Output Chat History.py"
"""
import os
import warnings
from typing import Literal

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from pydantic import BaseModel, Field


# ------------------------------------------------------------
# The shape I want back
# ------------------------------------------------------------
class EscortDecision(BaseModel):
    """What the robot should do for a visitor."""
    action: Literal["escort", "answer", "wait", "call_staff"]
    destination: Literal["counter", "atm", "manager", "exit"] | None = None
    say: str = Field(min_length=1, max_length=200, description="One or two short sentences for the visitor")
    confidence: float = Field(ge=0, le=1)


# ------------------------------------------------------------
# 1. Parsers
# ------------------------------------------------------------
print("=== 1. Output parsers ===")
reply = AIMessage('```json\n{"action": "escort", "destination": "atm", "say": "Please follow me.", "confidence": 0.92}\n```')
print("StrOutputParser    ->", repr(StrOutputParser().invoke(reply)[:40]) + "...")
print("JsonOutputParser   ->", JsonOutputParser().invoke(reply), " (it strips the ```json fence)")
parser = PydanticOutputParser(pydantic_object=EscortDecision)
decision = parser.invoke(reply)
print("PydanticOutputParser ->", repr(decision))
print("  decision.destination =", decision.destination, "<- a real Python object I can use")

instructions = parser.get_format_instructions()
print(f"\nFormat instructions the parser writes for the prompt ({len(instructions)} chars), starts:")
print("  " + instructions[:150].replace("\n", " ") + "...")

# ------------------------------------------------------------
# 2. Broken output
# ------------------------------------------------------------
print("\n=== 2. When the model gets it wrong ===")
bad_replies = {
    "not JSON at all": "Sure! I'll take them to the ATM.",
    "missing 'say'": '{"action": "escort", "destination": "atm", "confidence": 0.9}',
    "made-up action": '{"action": "dance", "say": "Yay", "confidence": 0.9}',
    "confidence 1.7": '{"action": "answer", "say": "Hello!", "confidence": 1.7}',
}
for name, text in bad_replies.items():
    try:
        parser.invoke(AIMessage(text))
        print(f"  {name:16s} -> accepted?!")
    except OutputParserException as err:
        first = str(err).split("\n")[0][:90]
        print(f"  {name:16s} -> rejected: {first}")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are EscortBot's brain. Destinations: counter, atm, manager, exit.\n{format_instructions}"),
    ("human", "{question}"),
]).partial(format_instructions=instructions)

# A fake model whose FIRST answer is broken and second is fine, to show a retry loop
model = FakeListChatModel(responses=[
    "I think the ATM!",
    '{"action": "escort", "destination": "atm", "say": "The ATM is this way, please follow me.", "confidence": 0.9}',
])


def decide(question, tries=2):
    """Parse; if it fails, send the error back to the model and ask again."""
    msgs = prompt.invoke({"question": question}).to_messages()
    for attempt in range(1, tries + 1):
        out = model.invoke(msgs)
        try:
            return parser.invoke(out), attempt
        except OutputParserException as err:
            msgs += [out, HumanMessage(f"That was not valid. Error: {str(err)[:200]}. Reply with JSON only.")]
    return EscortDecision(action="call_staff", say="Let me call a staff member.", confidence=0.0), tries


d, attempts = decide("I need cash")
print(f"\ndecide('I need cash') -> {d.action} {d.destination} after {attempts} attempt(s)")
print("If every try fails, the robot falls back to call_staff: never crash in front of a customer.")

# ------------------------------------------------------------
# 3. with_structured_output (real providers)
# ------------------------------------------------------------
print("\n=== 3. with_structured_output ===")
if os.environ.get("OPENAI_API_KEY"):
    from langchain.chat_models import init_chat_model
    llm = init_chat_model("gpt-4o-mini", model_provider="openai", temperature=0)
    structured = llm.with_structured_output(EscortDecision)      # schema goes to the provider as a tool
    for q in ("I need cash", "Assalam o alaikum", "what's the weather?"):
        print(f"  {q!r} -> {structured.invoke(q)!r}")
else:
    print("""  (no OPENAI_API_KEY: not run)
  llm.with_structured_output(EscortDecision) sends my schema to the provider (as a tool / JSON mode),
  so the model must fill exactly these fields: no format instructions, no fence stripping,
  and the result is already an EscortDecision. Parsers (part 1) are the fallback for models
  without tool calling, e.g. some small Ollama models.""")

# ------------------------------------------------------------
# 4. Chat history
# ------------------------------------------------------------
print("\n=== 4. Chat history per visitor ===")
print("(LangChain 1.x marks RunnableWithMessageHistory as deprecated in favour of LangGraph memory,")
print(" which is Week 11. It still works and shows the idea clearly, so I use it here.)")
warnings.filterwarnings("ignore", message=".*deprecated.*")
STORE: dict[str, InMemoryChatMessageHistory] = {}


def history_for(session_id: str) -> InMemoryChatMessageHistory:
    return STORE.setdefault(session_id, InMemoryChatMessageHistory())


chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are EscortBot. Be brief."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
chat_model = FakeListChatModel(responses=[
    "Welcome Ayesha! How can I help?", "The ATM is on the right, follow me.",
    "Hello! How can I help?", "You asked about the ATM, Ayesha. It's on the right.",
])
seen_prompts = []
chat = RunnableWithMessageHistory(
    chat_prompt | (lambda p: seen_prompts.append(p.to_messages()) or p) | chat_model | StrOutputParser(),
    history_for, input_messages_key="question", history_messages_key="history")

talk = [("visitor-1", "Hi, I'm Ayesha"), ("visitor-1", "Where is the ATM?"),
        ("visitor-2", "Hello"), ("visitor-1", "What did I ask you about, and what's my name?")]
for sid, q in talk:
    ans = chat.invoke({"question": q}, config={"configurable": {"session_id": sid}})
    print(f"  [{sid}] {q!r} -> {ans!r}  (model saw {len(seen_prompts[-1])} messages)")
print("visitor-2's history is separate:", [m.content for m in STORE["visitor-2"].messages])

# Long chats get expensive (Day 51): keep only the last few messages
long = [SystemMessage("You are EscortBot.")] + [m for i in range(10) for m in
        (HumanMessage(f"question {i}"), AIMessage(f"answer {i}"))]
short = trim_messages(long, max_tokens=5, token_counter=len, strategy="last",
                      include_system=True, start_on="human")
print(f"\ntrim_messages: {len(long)} messages -> {len(short)}:", [m.content for m in short])
print("(token_counter=len counts messages; with a real model I'd pass the model to count tokens)")
