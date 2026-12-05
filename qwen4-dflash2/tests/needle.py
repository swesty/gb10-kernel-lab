"""needle.py WORDS... — prefix-cache correctness on a running server (VLLM_URL, default http://127.0.0.1:8000).

For each prompt size (in filler words, ~1 token each) it plants 8 codes, then asks for them three times
at temperature 0 with thinking off: cold (a unique cache_salt forces a full prefill), an unsalted send
that primes the cache, and an identical warm resend. PASS = 8/8 cold and 8/8 warm at every size, with
warm hits close to the prompt length. A wrong GDN-state restore shows up as a warm miss or degenerate
text; a formatting difference with all 8 codes is not a failure.
"""
import json, os, random, re, sys, time, urllib.request, uuid
BASE = os.environ.get("VLLM_URL", "http://127.0.0.1:8000").rstrip("/")
if os.environ.get("VLLM_API_KEY"):  # optional; vLLM checks the key on /v1 only
    _op = urllib.request.build_opener()
    _op.addheaders = [("Authorization", "Bearer " + os.environ["VLLM_API_KEY"])]
    urllib.request.install_opener(_op)
MODEL = json.load(urllib.request.urlopen(BASE + "/v1/models", timeout=30))["data"][0]["id"]

def metrics():
    t = urllib.request.urlopen(BASE + "/metrics", timeout=10).read().decode()
    def g(name):
        return sum(float(l.rsplit(" ", 1)[1]) for l in t.splitlines()
                   if l.startswith(name) and not l.startswith("#"))
    return {"hits": g("vllm:prefix_cache_hits_total"), "acc": g("vllm:spec_decode_num_accepted_tokens_total"),
            "drafts": g("vllm:spec_decode_num_drafts_total")}

def ask(prompt, salt=None):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 400,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    if salt:
        body["cache_salt"] = salt
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    m0 = metrics(); t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    dt = time.time() - t; m1 = metrics()
    txt = r["choices"][0]["message"]["content"] or ""
    acc = m1["acc"] - m0["acc"]; dr = m1["drafts"] - m0["drafts"]
    return txt, dt, r["usage"]["prompt_tokens"], m1["hits"] - m0["hits"], (1 + acc / dr) if dr else 0

for words in map(int, sys.argv[1:]):
    rng = random.Random(words)
    codes = [f"{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(1000, 9999)}" for _ in range(8)]
    vocab = "the of and to in is was for on that with as by at from his her an were which this be are or had".split()
    filler = [" ".join(rng.choice(vocab) for _ in range(words // 9)) for _ in range(9)]
    parts = []
    for i in range(9):
        parts.append(filler[i])
        if i < 8:
            parts.append(f"\nSECRET CODE {i+1} IS {codes[i]}.\n")
    prompt = "".join(parts) + "\n\nList SECRET CODE 1 through 8 in order, one per line as 'N: CODE'. Nothing else."
    cold, tc, pt, hc, alc = ask(prompt, salt=uuid.uuid4().hex)
    ask(prompt)  # prime unsalted cache
    warm, tw, _, hw, alw = ask(prompt)
    rc = sum(c in cold for c in codes); rw = sum(c in warm for c in codes)
    print(f"{pt:>7} tok | cold {rc}/8 {tc:5.1f}s hits={hc:.0f} AL={alc:.2f} | warm {rw}/8 {tw:5.1f}s "
          f"hits={hw:.0f} AL={alw:.2f} | identical={cold.strip() == warm.strip()}")
    if cold.strip() != warm.strip():
        print("   cold:", repr(cold[:160])); print("   warm:", repr(warm[:160]))
