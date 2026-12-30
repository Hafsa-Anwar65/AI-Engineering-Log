# 📝 Week 9 · LangChain from the Basics

> My notes, in my own words. One section per day.

**Days this week:**
[Day 58](#-day-58--why-langchain-messages-prompts-providers) ·
[Day 59](#-day-59--lcel-runnables-pipe-parallel-passthrough) · Day 60 · Day 61 · Day 62 · Day 63 · Day 64

**Goal of the week:** an LLM writes EscortBot's answer from the Week 8 search results, with the source, through LangChain.

---

## 📅 Day 58 · Why LangChain; Messages, Prompts, Providers

**Date:** Dec 28, 2026
**Code:** [`Day 58 - LangChain Chat Models Messages Prompts.py`](./Day%2058%20-%20LangChain%20Chat%20Models%20Messages%20Prompts.py)

### 1. Messages

Every chat model takes a **list of messages**:

| Type | Who | Example |
|---|---|---|
| `SystemMessage` | My rules for the model | "You are EscortBot, a polite robot in a bank..." |
| `HumanMessage` | The visitor | "Where is the ATM?" |
| `AIMessage` | The model's reply | "Please follow me..." |

The model **remembers nothing**: turn 2 sends the whole list again (4 messages: system, human, ai, human). That's why long chats get expensive (Day 51).

### 2. Prompt Templates

Fill-in-the-blanks prompts, so the wording lives in one place:

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are EscortBot at {branch}. Reply in {language}. Be brief and polite."),
    ("human", "{question}"),
])
prompt.invoke({"branch": "Demo Bank, Clifton", "language": "Roman Urdu", "question": "Manager kahan hain?"})
```

**Few-shot** = show 2 examples of the exact answer format I want:

```text
SystemMessage  Turn the visitor's words into ACTION, DEST and SAY, exactly like the examples.
HumanMessage   I lost my card
AIMessage      ACTION=escort DEST=counter SAY=I'm sorry! Let's block it at the counter.
HumanMessage   hello
AIMessage      ACTION=answer DEST=none SAY=Welcome to Demo Bank! How can I help?
HumanMessage   I want to withdraw cash          <- the real question
```

`MessagesPlaceholder("history")` = a slot where earlier turns get inserted.

### 3. Switching Providers

```python
PROVIDERS = {"OPENAI_API_KEY": ("openai", "gpt-4o-mini"),
             "ANTHROPIC_API_KEY": ("anthropic", "claude-haiku-4-5"),
             "GROQ_API_KEY": ("groq", "llama-3.1-8b-instant"),
             "OLLAMA": ("ollama", "llama3.2")}           # free, on my own laptop
model = init_chat_model(model, model_provider=provider, temperature=0.2)
```

`get_model()` is the **only** place that knows which company I use. All 4 build the right class (`ChatOpenAI`, `ChatAnthropic`, `ChatGroq`, `ChatOllama`) ✅. Change provider = change one environment variable, no code change.

| Provider | Why I'd pick it |
|---|---|
| OpenAI / Anthropic | Strongest answers |
| Groq | Very fast open models (good for a robot that must reply quickly) |
| Ollama | Free, offline, private: runs on my laptop |

### 4. The First Chain

```python
chain = prompt | model | StrOutputParser()       # each step's output feeds the next
chain.invoke({...})   # -> a plain string
chain.batch([...])    # several at once
chain.stream({...})   # pieces one by one: the robot can start talking before the answer is done
```

> ⚠️ I had no API key in this run, so the script used LangChain's **fake chat model**, which returns canned replies in order. That's why "Where is the cash deposit machine?" got a greeting back. The **plumbing** is real (messages, templates, chains, batch, stream); real answers come when I set a key or run Ollama.

### 5. Why LangChain (and When Not)

| ✅ For | ❌ Against |
|---|---|
| One interface for every provider | An extra layer to learn |
| Templates, few-shot, history, streaming, batching built in | For one simple call, the provider's SDK is shorter |
| Chains now; tools, RAG and LangGraph agents later | It changes fast: pin versions |

---

## 📅 Day 59 · LCEL: Runnables, Pipe, Parallel, Passthrough

**Date:** Dec 29, 2026
**Code:** [`Day 59 - LCEL Runnables Parallel Passthrough.py`](./Day%2059%20-%20LCEL%20Runnables%20Parallel%20Passthrough.py)

### 1. Runnable = a Lego Brick

Every step (a prompt, a model, a parser, **any** Python function) is a **Runnable** with the same buttons: `.invoke()`, `.batch()`, `.stream()`. Snap them together with `|`.

```python
clean = RunnableLambda(lambda t: " ".join(t.lower().split()))
(clean | count_words).invoke("  Where   is the ATM?  ")      # -> 4
```

### 2. The Building Blocks

| Block | Does | My result |
|---|---|---|
| `a \| b` | Output of a → input of b | `clean \| count_words` → 4 |
| `RunnableParallel` (or a plain dict) | Several steps on the same input, **at the same time** | Two 0.5 s steps → **0.50 s**, not 1.0 s |
| `RunnablePassthrough()` | Hands the input on unchanged | |
| `RunnablePassthrough.assign(...)` | Keeps the input dict and **adds** keys | `{question, people}` → `{question, people, words, loud}` |
| `.batch(..., max_concurrency=n)` | Many inputs, n at a time | 6 × 0.3 s: **1.81 s** → 0.60 s → 0.30 s |
| `.stream()` | Pieces as they come | `[Please][follow][me]...` |
| `.with_retry()` | Try again on errors | "ok after 3 tries" |
| `.with_fallbacks([b])` | If it fails, use b | "backup model answered" |
| `RunnableBranch` | Pick a path by condition | greeting / card help / FAQ search |

`max_concurrency` = go fast **without** hitting the provider's rate limit.

### 3. Week 8 + LangChain: the Real Pipeline

```python
rag = (
    {"context": RunnableLambda(retrieve), "question": RunnablePassthrough()}   # dict = parallel
    | prompt | model | StrOutputParser()
)
```

```text
question ─┬─> retrieve (my Week 8 hybrid search) ─┐
          └─> passthrough ─────────────────────────┴─> prompt -> model -> parser -> answer
```

For "someone stole my card", my search put **real** context into the prompt:

```text
[consumer_rights_notes.md · Suspicious calls and messages] ... Report a lost card to your bank at once ...
[demo_bank_guide.md · Cards > Lost or stolen card] ... block it at once in the mobile app under Cards,
then Block card, or call the 24-hour helpline at 111-000-111 ...
```

The system prompt says: *answer ONLY from the context, else say you'll call staff*. That's the core idea of RAG (Week 10) in 4 lines.

> ⚠️ Again no API key, so the final answer came from the fake model. Everything **before** the model (search, context, prompt) is real output.

`rag.get_graph().draw_ascii()` draws the whole pipeline (needs `pip install grandalf`).

---

## 📅 Day 60 · Output Parsers, Structured Output, Chat History

**Date:** Dec 30, 2026
**Code:** [`Day 60 - Output Parsers Structured Output Chat History.py`](./Day%2060%20-%20Output%20Parsers%20Structured%20Output%20Chat%20History.py)

### 1. Why

A robot can't act on a paragraph like *"Sure! I'll take them to the ATM."* It needs fields it can trust:

```python
class EscortDecision(BaseModel):
    action: Literal["escort", "answer", "wait", "call_staff"]
    destination: Literal["counter", "atm", "manager", "exit"] | None = None
    say: str = Field(min_length=1, max_length=200)
    confidence: float = Field(ge=0, le=1)
```

### 2. Output Parsers

| Parser | Turns the reply into | Note |
|---|---|---|
| `StrOutputParser` | A string | Day 58 |
| `JsonOutputParser` | A dict | Strips the ` ```json ` fence models love to add |
| `PydanticOutputParser` | An `EscortDecision` object, **checked** | `.get_format_instructions()` writes the "reply in this JSON schema" text for the prompt (1,052 characters) |

It rejected every broken reply I tried:

| Reply | Result |
|---|---|
| "Sure! I'll take them to the ATM." | ❌ not JSON |
| JSON without `say` | ❌ missing field |
| `"action": "dance"` | ❌ not an allowed action |
| `"confidence": 1.7` | ❌ must be 0–1 |

### 3. Retry, Then Fall Back

```python
for attempt in range(1, tries + 1):
    out = model.invoke(msgs)
    try:
        return parser.invoke(out)
    except OutputParserException as err:
        msgs += [out, HumanMessage(f"That was not valid. Error: {err}. Reply with JSON only.")]
return EscortDecision(action="call_staff", say="Let me call a staff member.", confidence=0.0)
```

Fake model: wrong the first time, right the second → `escort atm after 2 attempts`. If every try fails: **call_staff**. The robot never crashes in front of a customer.

### 4. with_structured_output

```python
structured = llm.with_structured_output(EscortDecision)
structured.invoke("I need cash")      # -> EscortDecision(action='escort', destination='atm', ...)
```

The schema goes to the provider as a **tool / JSON mode**, so the model must fill exactly these fields: no format instructions, no fence stripping. Best choice when the model supports tool calling; parsers are the fallback for models that don't (some small Ollama models).

> ⚠️ Needs a real key, so this part only prints the explanation in my run. Parts 2, 3 and 5 ran for real (with the fake model's replies).

### 5. Chat History per Visitor

```python
chat = RunnableWithMessageHistory(chain, history_for, input_messages_key="question",
                                  history_messages_key="history")
chat.invoke({"question": "Where is the ATM?"}, config={"configurable": {"session_id": "visitor-1"}})
```

| Turn | Visitor | Messages the model saw |
|:-:|---|:-:|
| 1 | visitor-1: "Hi, I'm Ayesha" | 2 |
| 2 | visitor-1: "Where is the ATM?" | 4 |
| 3 | visitor-2: "Hello" | 2 (separate history) |
| 4 | visitor-1: "What did I ask, and what's my name?" | **6** |

Long chats cost more every turn, so `trim_messages(..., strategy="last", include_system=True)` keeps the system message + the last few turns: **21 → 5 messages**.

> 💡 LangChain 1.x marks `RunnableWithMessageHistory` as **deprecated**: memory now lives in **LangGraph** (Week 11). The idea is the same: a history per session id.

---

