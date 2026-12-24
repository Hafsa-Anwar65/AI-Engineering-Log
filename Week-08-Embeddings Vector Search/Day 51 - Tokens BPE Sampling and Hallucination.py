"""
Day 51 · Tokens & BPE, context windows & cost; temperature, top-p; why models hallucinate

1. BPE (byte-pair encoding) from scratch: how text becomes tokens
2. Tokens -> context window and cost
3. Temperature and top-p, on a real next-word distribution
4. Why models hallucinate: a tiny language model that sounds right and is wrong

Plain Python + NumPy. If tiktoken is installed and online, it also shows GPT's real tokenizer.

    python "Day 51 - Tokens BPE Sampling and Hallucination.py"
"""
import random
import re
from collections import Counter, defaultdict

import numpy as np

# A small corpus in the style of bank help pages (my own sentences)
CORPUS = """
You can open a savings account with your CNIC and a proof of income.
You can deposit a cheque at the counter or at a cash deposit machine.
The ATM limit for withdrawal is set by your bank and your card type.
To block your debit card, call the helpline or use the mobile app.
You can withdraw cash from any ATM that shows the network logo.
To open a current account, visit the branch with your CNIC.
The helpline is open all day, every day, for card blocking.
Your account statement is available in the mobile app every month.
To deposit cash, fill the deposit slip and give it at the counter.
The branch is closed on public holidays, but ATMs keep working.
""".strip().lower()


# ------------------------------------------------------------
# 1. BPE from scratch
# ------------------------------------------------------------
def train_bpe(text: str, n_merges: int):
    """Start from single characters, repeatedly glue the most common neighbouring pair."""
    words = Counter(re.findall(r"[a-z]+|[^\sa-z]", text))
    vocab = {tuple(w) + ("</w>",): c for w, c in words.items()}   # </w> marks the end of a word
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for symbols, count in vocab.items():
            for a, b in zip(symbols, symbols[1:]):
                pairs[a, b] += count
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        merges.append(best)
        new_vocab = {}
        for symbols, count in vocab.items():
            out, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best:
                    out.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            new_vocab[tuple(out)] = count
        vocab = new_vocab
    return merges


def bpe_encode(text: str, merges):
    tokens = []
    for word in re.findall(r"[a-z]+|[^\sa-z]", text.lower()):
        symbols = list(word) + ["</w>"]
        for a, b in merges:                        # apply merges in the order they were learned
            i, out = 0, []
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            symbols = out
        tokens.extend(symbols)
    return tokens


print("=== 1. BPE from scratch ===")
merges = train_bpe(CORPUS, n_merges=120)
print("First 8 merges learned:", [a + b for a, b in merges[:8]])
for s in ["You can deposit a cheque at the counter.", "Withdrawal from the ATM", "Cryptocurrency"]:
    toks = bpe_encode(s, merges)
    print(f"{s!r:44s} -> {len(toks):2d} tokens: {' | '.join(t.replace('</w>', '_') for t in toks)}")
print("Common words become 1 token; a word the corpus never saw ('cryptocurrency') breaks into pieces.")

for n in (0, 30, 120, 300):
    m = train_bpe(CORPUS, n)
    print(f"  {n:3d} merges -> whole corpus = {len(bpe_encode(CORPUS, m)):4d} tokens")

try:
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    for s in ["You can deposit a cheque at the counter.", "Aap ka ATM card block ho gaya hai", "میرا کارڈ بلاک ہے"]:
        print(f"  GPT tokenizer: {s!r} -> {len(enc.encode(s))} tokens")
except Exception as err:                           # needs a one-time download
    print(f"  (tiktoken not available here: {type(err).__name__})")

# ------------------------------------------------------------
# 2. Context window and cost
# ------------------------------------------------------------
print("\n=== 2. Context window & cost ===")
# Rule of thumb for English: 1 token ~ 4 characters ~ 0.75 words.
# Prices change: these are EXAMPLE numbers, check the provider's page.
PRICE_IN, PRICE_OUT = 0.15, 0.60                    # $ per 1M tokens (example small model)
question_tokens, faq_tokens, answer_tokens = 30, 1_500, 120
per_call = (question_tokens + faq_tokens) * PRICE_IN / 1e6 + answer_tokens * PRICE_OUT / 1e6
print(f"One visitor question + 1,500 tokens of FAQ context + a 120-token answer: ${per_call:.6f}")
print(f"500 questions a day for 30 days: ${per_call * 500 * 30:.2f} per month")
window = 128_000
print(f"A {window:,}-token context window holds about {window * 0.75:,.0f} words: input + output together.")
print("Longer prompt = more cost AND more latency, so send only the FAQ parts that matter (RAG, Week 10).")

# ------------------------------------------------------------
# 3. Temperature and top-p
# ------------------------------------------------------------
print("\n=== 3. Temperature & top-p ===")
words = re.findall(r"[a-z]+", CORPUS)
following = defaultdict(Counter)
for a, b in zip(words, words[1:]):
    following[a][b] += 1

# Pretend model scores (logits) for the next word after "Your ATM card is ..."
cands = ["blocked", "active", "expired", "ready", "delivered", "pizza"]
logits = np.array([3.0, 2.2, 1.4, 1.0, 0.6, -2.0])


def softmax(x, t):
    z = x / t
    e = np.exp(z - z.max())
    return e / e.sum()


def top_p_filter(probs, p):
    """Keep the smallest set of most-likely words whose probabilities add up to >= p."""
    order = np.argsort(-probs)
    keep = order[: np.searchsorted(np.cumsum(probs[order]), p) + 1]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()


print("Next word after 'Your ATM card is ...':")
for t in (0.2, 1.0, 2.0):
    probs = softmax(logits, t)
    print(f"  temperature {t}: " + ", ".join(f"{w} {p:.2f}" for w, p in zip(cands, probs)))
probs = softmax(logits, 1.0)
for p in (0.5, 0.9):
    kept = top_p_filter(probs, p)
    print(f"  top-p {p}: keeps " + ", ".join(w for w, k in zip(cands, kept) if k > 0))
print("Low temperature = almost always the top word (safe, good for a bank).")
print("High temperature = even 'pizza' gets a real chance. top-p cuts off the silly tail.")

# ------------------------------------------------------------
# 4. Hallucination
# ------------------------------------------------------------
print("\n=== 4. A tiny model that 'hallucinates' ===")
# A bigram model only knows which word tends to follow which. It has no idea what is TRUE.
rng = random.Random(51)


def generate(start, n=14, temperature=1.0):
    out = [start]
    for _ in range(n):
        nxt = following.get(out[-1])
        if not nxt:
            break
        ws = list(nxt)
        p = softmax(np.log(np.array([nxt[w] for w in ws], dtype=float)), temperature)
        out.append(rng.choices(ws, weights=p)[0])
    return " ".join(out)


sentences = [s.strip().rstrip(".") for s in CORPUS.split("\n")]
for start in ["the", "you", "to", "your"]:
    g = generate(start, n=9, temperature=0.7)
    real = any(g in s for s in sentences)
    print(f"  {g!r}\n     -> {'copied from the corpus' if real else 'NEW: built from real pieces, but nobody said it'}")
print("It mixes real pieces into confident new claims. Big LLMs do this in a smarter way:")
print("they predict LIKELY text, not CHECKED facts. Fix: give the facts in the prompt (RAG) + check answers.")
