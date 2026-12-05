#!/usr/bin/env python3
"""gate_check.py LABEL PORT OUTDIR — prefix-cache correctness of a vLLM server (stdlib only).

Needs the server started with VLLM_SERVER_DEV_MODE=1 (POST /reset_prefix_cache) and
--enable-prompt-tokens-details (without it vLLM omits usage.prompt_tokens_details.cached_tokens and
no cache state can be shown). Server at VLLM_HOST (default 127.0.0.1):PORT; optional VLLM_API_KEY.

All greedy, thinking off, one request at a time:
  1. cold vs cold  (reset between)         -> determinism floor (spec decode is not bit-deterministic)
  2. cold vs warm  (same prompt, full hit)  -> prefix-hit restoration of the GDN state
  3. multi-turn: turn k after turns 1..k-1 (partial hit) and again (full hit), vs a cold send

Verdict (summary.verdict):
  INCONCLUSIVE  a cache state was not demonstrated: cached_tokens missing, a cold request reused
                cache, a full hit reused < half the prompt, or a partial hit reused nothing or everything
                (or no cold/cold pair reproduced, which leaves no floor to judge the hit paths against)
  FAIL          states demonstrated, but a hit path matches its cold reference less often than
                cold matches cold (the determinism floor)
  PASS          states demonstrated and no hit path is worse than the floor
A hit that diverges early while cold/cold agrees is the signature of broken hybrid-GDN prefix
caching (vllm#55600).
"""
import json, os, sys, time, urllib.request

ARM, PORT, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
BASE = f"http://{os.environ.get('VLLM_HOST', '127.0.0.1')}:{PORT}"
# Optional API key from the environment (never argv).
AUTH = {"Authorization": f"Bearer {os.environ['VLLM_API_KEY']}"} if os.environ.get("VLLM_API_KEY") else {}
os.makedirs(OUT, exist_ok=True)
MODEL = json.load(urllib.request.urlopen(
    urllib.request.Request(BASE + "/v1/models", headers=AUTH), timeout=30))["data"][0]["id"]


def post(path, body=None, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json", **AUTH}, method="POST")
    return json.load(urllib.request.urlopen(req, timeout=timeout)) if body is not None else \
        urllib.request.urlopen(req, timeout=timeout).read()


def reset():
    post("/reset_prefix_cache")
    time.sleep(0.5)


def chat(messages, max_tokens=200):
    r = post("/v1/chat/completions", {
        "model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
        "logprobs": True, "top_logprobs": 1, "chat_template_kwargs": {"enable_thinking": False}})
    ch = r["choices"][0]
    toks = [(t["token"], t["logprob"]) for t in (ch.get("logprobs") or {}).get("content") or []]
    cached = ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    return {"text": ch["message"]["content"], "toks": toks, "prompt_tokens": r["usage"]["prompt_tokens"],
            "cached": cached}


def cmp(ref, hit):
    n = min(len(ref["toks"]), len(hit["toks"]))
    first = next((i for i in range(n) if ref["toks"][i][0] != hit["toks"][i][0]), None)
    upto = first if first is not None else n
    d = sorted(abs(ref["toks"][i][1] - hit["toks"][i][1]) for i in range(upto)) or [0.0]
    return {"exact": ref["text"] == hit["text"], "first_diff_tok": first, "compared": n,
            "max_dlogp_before_diff": round(d[-1], 5),
            "cached_ref": ref["cached"], "cached_hit": hit["cached"],
            "prompt_tokens": hit["prompt_tokens"]}


TEXT = open("/usr/share/common-licenses/GPL-3").read()
DOCS = [TEXT[0:12000], TEXT[12000:24000], TEXT[24000:35000]]
QS = ["List the three most important obligations in this text.",
      "Now explain the second one in more detail, with an example.",
      "Summarise our whole discussion in two sentences."]
res = {"arm": ARM, "cold_cold": [], "cold_warm": [], "multiturn": []}

for doc in DOCS:
    msgs = [{"role": "user", "content": f"{doc}\n\n{QS[0]}"}]
    reset(); c1 = chat(msgs)
    reset(); c2 = chat(msgs)
    w = chat(msgs)
    res["cold_cold"].append(cmp(c1, c2))
    res["cold_warm"].append(cmp(c2, w))

for doc in DOCS:
    convo = [{"role": "user", "content": f"{doc}\n\n{QS[0]}"}]
    reset(); t1 = chat(convo)
    convo += [{"role": "assistant", "content": t1["text"]}]
    for k in (1, 2):
        convo_k = convo + [{"role": "user", "content": QS[k]}]
        partial = chat(convo_k)
        full = chat(convo_k)
        reset(); cold = chat(convo_k)
        res["multiturn"].append({"turn": k + 1, "partial_vs_cold": cmp(cold, partial),
                                 "full_vs_cold": cmp(cold, full)})
        convo = convo_k + [{"role": "assistant", "content": cold["text"]}]
        chat(convo + [{"role": "user", "content": "ok"}], max_tokens=1)


def tally(rows):
    return {"n": len(rows), "exact": sum(r["exact"] for r in rows),
            "first_diff": [r["first_diff_tok"] for r in rows],
            "cached_hit": [r["cached_hit"] for r in rows],
            "prompt_tokens": [r["prompt_tokens"] for r in rows]}


partial_rows = [m["partial_vs_cold"] for m in res["multiturn"]]
full_rows = [m["full_vs_cold"] for m in res["multiturn"]]
groups = {"cold_cold": res["cold_cold"], "cold_warm": res["cold_warm"],
          "partial_vs_cold": partial_rows, "full_vs_cold": full_rows}
summary = {k: tally(v) for k, v in groups.items()}

problems = []
every = [r for rows in groups.values() for r in rows]
if any(r["cached_ref"] is None or r["cached_hit"] is None for r in every):
    problems.append("cached_tokens missing (is --enable-prompt-tokens-details set?)")
else:
    cold_refs = [r["cached_ref"] for r in every] + [r["cached_hit"] for r in res["cold_cold"]]
    if any(c > 0 for c in cold_refs):
        problems.append(f"a cold request reused cache (cached={max(cold_refs)}); reset did not take")
    for name, rows in (("cold_warm", res["cold_warm"]), ("full_vs_cold", full_rows)):
        short = [(r["cached_hit"], r["prompt_tokens"]) for r in rows if r["cached_hit"] < r["prompt_tokens"] / 2]
        if short:
            problems.append(f"{name}: full hit reused under half the prompt {short}")
    bad = [(r["cached_hit"], r["prompt_tokens"]) for r in partial_rows
           if not 0 < r["cached_hit"] < r["prompt_tokens"]]
    if bad:
        problems.append(f"partial_vs_cold: not a partial hit {bad}")

floor = summary["cold_cold"]["exact"] / summary["cold_cold"]["n"]
if floor == 0:
    # No cold/cold pair reproduced, so there is no floor to judge the hit paths against:
    # "no hit path is worse than 0" would pass anything.
    problems.append(f"cold/cold matched 0 of {summary['cold_cold']['n']}; no determinism floor to judge hits")
worse = [k for k in ("cold_warm", "partial_vs_cold", "full_vs_cold")
         if summary[k]["exact"] / summary[k]["n"] < floor]
if problems:
    verdict = "INCONCLUSIVE"
elif worse:
    verdict = "FAIL"
else:
    verdict = "PASS"
summary.update({"verdict": verdict, "problems": problems, "worse_than_floor": worse,
                "floor_exact_rate": round(floor, 3)})
res["summary"] = summary
json.dump(res, open(f"{OUT}/gate.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
