"""
Day 58 · Why LangChain; chat models & messages, prompt templates, switching providers

1. Messages: the shape every chat model takes (system / human / ai)
2. Prompt templates: fill-in-the-blanks prompts, few-shot examples, chat history
3. One function that returns OpenAI, Anthropic, Groq or Ollama: same code for all
4. prompt | model | parser: the first chain

Set ONE of these and the script uses a real model:
    OPENAI_API_KEY · ANTHROPIC_API_KEY · GROQ_API_KEY · or run Ollama locally (OLLAMA=1)
With none set, it uses LangChain's fake chat model, so everything still runs (offline, free).

    pip install langchain langchain-openai langchain-anthropic langchain-groq langchain-ollama
    python "Day 58 - LangChain Chat Models Messages Prompts.py"
"""
import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate, MessagesPlaceholder

# ------------------------------------------------------------
# 3. Provider switch (defined first, used everywhere)
# ------------------------------------------------------------
PROVIDERS = {   # env var that must be set -> (provider, a small cheap model)
    "OPENAI_API_KEY": ("openai", "gpt-4o-mini"),
    "ANTHROPIC_API_KEY": ("anthropic", "claude-haiku-4-5"),
    "GROQ_API_KEY": ("groq", "llama-3.1-8b-instant"),
    "OLLAMA": ("ollama", "llama3.2"),                # free, runs on my laptop: `ollama pull llama3.2`
}
FAKE_REPLIES = [
    "Please follow me to the ATM. It's on the right, next to the exit.",
    "Of course! You can deposit a cheque at the counter. I'll walk you there.",
    "Assalam o alaikum! I can take you to the counter, the ATM, the manager or the exit.",
    "Your card can be blocked in the app under Cards, then Block card.",
]


def get_model(temperature: float = 0.2):
    """The ONLY place that knows which company's model I use. Change provider = change env var."""
    for env, (provider, model) in PROVIDERS.items():
        if os.environ.get(env):
            return init_chat_model(model, model_provider=provider, temperature=temperature), f"{provider}:{model}"
    return FakeListChatModel(responses=FAKE_REPLIES), "fake (no API key set)"


model, model_name = get_model()
print("Model:", model_name)

# ------------------------------------------------------------
# 1. Messages
# ------------------------------------------------------------
print("\n=== 1. Messages ===")
messages = [
    SystemMessage("You are EscortBot, a polite robot in a bank branch. Answer in one or two short sentences."),
    HumanMessage("Where is the ATM?"),
]
reply = model.invoke(messages)
print(f"{type(reply).__name__}: {reply.content}")
print("Every provider gets the same list of messages; LangChain converts it to each company's format.")

# A conversation = the whole list each time (the model itself remembers nothing)
history = messages + [reply, HumanMessage("And where do I deposit a cheque?")]
print("Turn 2 sends", len(history), "messages:", [type(m).__name__ for m in history])
print("Reply:", model.invoke(history).content)

# ------------------------------------------------------------
# 2. Prompt templates
# ------------------------------------------------------------
print("\n=== 2. Prompt templates ===")
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are EscortBot at {branch}. Reply in {language}. Be brief and polite."),
    ("human", "{question}"),
])
filled = prompt.invoke({"branch": "Demo Bank, Clifton", "language": "Roman Urdu", "question": "Manager kahan hain?"})
for m in filled.to_messages():
    print(f"  {type(m).__name__:14s} {m.content}")
print("Template variables:", prompt.input_variables)

# Few-shot: show the model 2 examples of the exact style I want
examples = [
    {"question": "I lost my card", "answer": "ACTION=escort DEST=counter SAY=I'm sorry! Let's block it at the counter."},
    {"question": "hello", "answer": "ACTION=answer DEST=none SAY=Welcome to Demo Bank! How can I help?"},
]
few_shot = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=ChatPromptTemplate.from_messages([("human", "{question}"), ("ai", "{answer}")]))
decider = ChatPromptTemplate.from_messages([
    ("system", "Turn the visitor's words into ACTION, DEST and SAY, exactly like the examples."),
    few_shot,
    MessagesPlaceholder("history", optional=True),     # earlier turns go here
    ("human", "{question}"),
])
built = decider.invoke({"question": "I want to withdraw cash"}).to_messages()
print(f"\nFew-shot prompt = {len(built)} messages:")
for m in built:
    print(f"  {type(m).__name__:14s} {m.content[:80]}")

# ------------------------------------------------------------
# 4. The first chain: prompt | model | parser
# ------------------------------------------------------------
print("\n=== 4. prompt | model | parser ===")
chain = prompt | model | StrOutputParser()           # LCEL: the output of each step feeds the next
answer = chain.invoke({"branch": "Demo Bank", "language": "English", "question": "Where is the cash deposit machine?"})
print("chain.invoke ->", repr(answer), "(a plain string, not a message object)")

answers = chain.batch([{"branch": "Demo Bank", "language": "English", "question": q}
                       for q in ("hello", "block my card")])
print("chain.batch  ->", answers)

print("chain.stream -> ", end="")
for piece in chain.stream({"branch": "Demo Bank", "language": "English", "question": "hi"}):
    print(piece, end="|", flush=True)
print("  (pieces arrive one by one: the robot can start speaking before the answer is finished)")

# ------------------------------------------------------------
# Why LangChain (and when not)
# ------------------------------------------------------------
print("""
=== Why LangChain ===
+ One interface for every provider: switching OpenAI -> Groq -> Ollama is one env var
+ Templates, few-shot, history, streaming, batching, retries come built in
+ Chains (and later tools, RAG, agents in LangGraph) snap together with |
- An extra layer to learn; for ONE simple call, the provider's own SDK is shorter
- It changes fast: pin versions in requirements.txt""")
