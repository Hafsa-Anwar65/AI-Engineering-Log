"""
Day 59 · LCEL: Runnables, the | pipe, RunnableParallel, RunnablePassthrough, streaming & batch

LCEL = LangChain Expression Language: small steps ("Runnables") snapped together with |.
Every Runnable has the same buttons: .invoke() .batch() .stream() (+ async versions).

1. Any Python function becomes a Runnable
2. | pipes one step into the next
3. RunnableParallel: several steps on the same input, at the same time
4. RunnablePassthrough: keep the input and add new keys to it
5. batch (with max_concurrency) and stream
6. Retries, fallbacks and routing
7. Week 8's FAQ search as a step -> a real "question -> context -> prompt" pipeline

    python "Day 59 - LCEL Runnables Parallel Passthrough.py"
"""
import os
import sys
import time
from pathlib import Path

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnableParallel, RunnablePassthrough

HERE = Path(__file__).parent

# ------------------------------------------------------------
# 1. Functions -> Runnables
# ------------------------------------------------------------
print("=== 1. Runnables ===")
clean = RunnableLambda(lambda text: " ".join(text.lower().split()))
count_words = RunnableLambda(lambda text: len(text.split()))
print("clean.invoke ->", repr(clean.invoke("  Where   is the ATM?  ")))

# ------------------------------------------------------------
# 2. The pipe
# ------------------------------------------------------------
print("\n=== 2. | pipe ===")
pipeline = clean | count_words                       # output of clean = input of count_words
print("clean | count_words ->", pipeline.invoke("  Where   is the ATM?  "))
print("A plain function is turned into a Runnable automatically when piped:",
      (clean | (lambda s: s.upper())).invoke("hello  there"))

# ------------------------------------------------------------
# 3. RunnableParallel
# ------------------------------------------------------------
print("\n=== 3. RunnableParallel ===")


def slow(name, seconds):
    def f(text):
        time.sleep(seconds)                          # pretend: a database, an API, a model
        return f"{name} done"
    return RunnableLambda(f)


both = RunnableParallel(faq=slow("faq search", 0.5), crowd=slow("crowd count", 0.5), words=count_words)
t0 = time.perf_counter()
out = both.invoke("where is the atm")
print(out, f"in {time.perf_counter() - t0:.2f}s (two 0.5 s steps ran side by side, not 1.0 s)")

# ------------------------------------------------------------
# 4. RunnablePassthrough
# ------------------------------------------------------------
print("\n=== 4. RunnablePassthrough ===")
keep_and_add = RunnablePassthrough.assign(words=lambda d: count_words.invoke(d["question"]),
                                          loud=lambda d: d["question"].upper())
print(keep_and_add.invoke({"question": "where is the atm", "people": 2}))
print("Passthrough on its own just hands the input on:",
      RunnableParallel(original=RunnablePassthrough(), n=count_words).invoke("hi there"))

# ------------------------------------------------------------
# 5. batch and stream
# ------------------------------------------------------------
print("\n=== 5. batch & stream ===")
step = slow("answer", 0.3)
qs = [f"q{i}" for i in range(6)]
for conc in (1, 3, 6):
    t0 = time.perf_counter()
    step.batch(qs, config={"max_concurrency": conc})
    print(f"batch of 6 with max_concurrency={conc}: {time.perf_counter() - t0:.2f}s")
print("max_concurrency protects me from provider rate limits while still going faster.")


def word_by_word(text):
    for w in text.split():
        yield w + " "


streamer = RunnableLambda(lambda q: "Please follow me to the ATM on the right") | RunnableLambda(word_by_word)
print("stream -> ", end="")
for piece in streamer.stream("where is the atm"):
    print(f"[{piece.strip()}]", end="", flush=True)
print()

# ------------------------------------------------------------
# 6. Retries, fallbacks, routing
# ------------------------------------------------------------
print("\n=== 6. retry, fallback, route ===")
calls = {"n": 0}


def flaky(text):
    calls["n"] += 1
    if calls["n"] < 3:
        raise TimeoutError("provider busy")
    return f"ok after {calls['n']} tries"


print("with_retry ->", RunnableLambda(flaky).with_retry(stop_after_attempt=3, wait_exponential_jitter=False).invoke("x"))


def always_down(text):
    raise ConnectionError("main model is down")


backup = RunnableLambda(lambda t: "backup model answered")
print("with_fallbacks ->", RunnableLambda(always_down).with_fallbacks([backup]).invoke("x"))

route = RunnableBranch(
    (lambda q: any(w in q.lower() for w in ("hello", "salam", "hi ")), RunnableLambda(lambda q: "greeting path")),
    (lambda q: "card" in q.lower(), RunnableLambda(lambda q: "card help path")),
    RunnableLambda(lambda q: "FAQ search path"),                          # default
)
for q in ("Assalam o alaikum", "my card is blocked", "branch hours?"):
    print(f"  route({q!r}) -> {route.invoke(q)}")

# ------------------------------------------------------------
# 7. Week 8 search as a step: question -> {context, question} -> prompt -> model
# ------------------------------------------------------------
print("\n=== 7. A real pipeline with Week 8's FAQ search ===")
sys.path.insert(0, str(HERE.parent / "Week-08-Embeddings Vector Search" / "Day 56 - Bank FAQ Semantic Search"))
try:
    from faq_search.build import build_index
    index = build_index(save=False)

    def retrieve(question):
        res = index.search(question, k=2)
        return "\n".join(f"[{h['source']} · {h['section']}] {h['text']}" for h in res["hits"])
except ImportError as err:                                           # repo not next to this file
    print("Week 8 engine not found, using a stub:", err)

    def retrieve(question):
        return "[stub] Cards > Lost or stolen card: block it at once in the app."

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are EscortBot. Answer ONLY from the context. If it isn't there, say you'll call staff.\n\n"
               "Context:\n{context}"),
    ("human", "{question}"),
])
model = FakeListChatModel(responses=["(fake model) Block it at once in the app under Cards, then Block card."])
if os.environ.get("OPENAI_API_KEY"):
    from langchain.chat_models import init_chat_model
    model = init_chat_model("gpt-4o-mini", model_provider="openai", temperature=0)

rag = (
    {"context": RunnableLambda(retrieve), "question": RunnablePassthrough()}   # a dict = RunnableParallel
    | prompt
    | model
    | StrOutputParser()
)
question = "someone stole my card"
filled = ({"context": RunnableLambda(retrieve), "question": RunnablePassthrough()} | prompt).invoke(question)
print("What the model is sent (the context comes from MY Week 8 search):")
for m in filled.to_messages():
    print(f"  {type(m).__name__}: {m.content[:900]}")
print("\nAnswer:", rag.invoke(question))
print("\nThe whole pipeline is ONE Runnable, so it also has .batch() and .stream() for free.")
try:
    print(rag.get_graph().draw_ascii())             # needs: pip install grandalf
except ImportError:
    print("(pip install grandalf to draw the pipeline)")
