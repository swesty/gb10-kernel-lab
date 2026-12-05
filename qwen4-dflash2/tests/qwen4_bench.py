#!/usr/bin/env python3
"""qwen4_bench.py LABEL PORT OUTDIR — quality and speed check of a vLLM server (stdlib only).
Server at VLLM_HOST (default 127.0.0.1):PORT; optional VLLM_API_KEY. Needs gsm8k_test.jsonl (fetch_gsm8k.sh).

Sections (each isolated, so one failure does not lose the rest):
  decode   real-text greedy decode at c=1 and c=4, thinking off: TTFT, tok/s, spec-decode acceptance
  gsm8k    48 GSM8K test questions, c=8, T=1.0 top_p 0.95 top_k 20, thinking ON: acceptance length
           (AL = 1 + accepted/drafts), throughput, rough accuracy. The DFlash2 tap go/no-go reads AL here.
  json     JSON mode, thinking off
  tool     one tool call, thinking off
  logprobs teacher-forced prompt top-1 per position, for cross-arm numerical equivalence
Prefill is not measured here (use `vllm bench serve`).
"""
import json, os, re, sys, threading, time, traceback, urllib.request

ARM, PORT, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
BASE = f"http://{os.environ.get('VLLM_HOST', '127.0.0.1')}:{PORT}"
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
OFF = {"enable_thinking": False}
# Optional API key from the environment (never argv).
AUTH = {"Authorization": f"Bearer {os.environ['VLLM_API_KEY']}"} if os.environ.get("VLLM_API_KEY") else {}


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **AUTH})
    return urllib.request.urlopen(req, timeout=timeout)


MODEL = json.load(urllib.request.urlopen(
    urllib.request.Request(BASE + "/v1/models", headers=AUTH), timeout=30))["data"][0]["id"]


def metrics():
    txt = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    out = {}
    for name in ("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_draft_tokens_total",
                 "vllm:spec_decode_num_drafts_total"):
        m = re.findall(rf"^{re.escape(name)}(?:{{[^}}]*}})? ([0-9.e+]+)$", txt, re.M)
        out[name] = sum(float(x) for x in m) if m else None
    return out


def spec_delta(m0, m1):
    a, d, n = ("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_draft_tokens_total",
               "vllm:spec_decode_num_drafts_total")
    if m0[a] is None:
        return {"accept_rate": None, "acceptance_length": None}
    acc, drafted, drafts = m1[a] - m0[a], m1[d] - m0[d], m1[n] - m0[n]
    return {"accepted": acc, "drafted": drafted, "drafts": drafts,
            "accept_rate": round(acc / drafted, 4) if drafted else None,
            "acceptance_length": round(1 + acc / drafts, 3) if drafts else None}


def chat_stream(messages, max_tokens=400, **sampling):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}}
    body.update(sampling)
    t0 = time.time(); first = None; usage = None; text = []; reasoning = []
    with post("/v1/chat/completions", body) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                for key, sink in (("content", text), ("reasoning_content", reasoning), ("reasoning", reasoning)):
                    c = delta.get(key)
                    if c:
                        if first is None:
                            first = time.time()
                        sink.append(c)
    t1 = time.time()
    n = usage["completion_tokens"]
    first = first or t1
    return {"ttft": first - t0, "dec_s": t1 - first, "tokens": n,
            "tps": (n - 1) / (t1 - first) if t1 > first else None,
            "text": "".join(text), "reasoning_chars": len("".join(reasoning))}


def run_conc(jobs, conc):
    res = [None] * len(jobs); idx = [0]; lock = threading.Lock()

    def worker():
        while True:
            with lock:
                i = idx[0]; idx[0] += 1
            if i >= len(jobs):
                return
            try:
                res[i] = jobs[i]()
            except Exception as e:  # keep the rest of the batch
                res[i] = {"error": repr(e)}
    ths = [threading.Thread(target=worker) for _ in range(conc)]
    t0 = time.time(); [t.start() for t in ths]; [t.join() for t in ths]
    return res, time.time() - t0


summary = {"arm": ARM, "model": MODEL}


def section(name):
    def wrap(fn):
        t0 = time.time()
        try:
            fn()
        except Exception:
            summary[name] = {"error": traceback.format_exc(limit=3)[-600:]}
        print(f"[{name}] {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
    return wrap


# Real text for the decode prompts: the GPL-3 file ships with Ubuntu (DGX OS too); BENCH_TEXT overrides it.
TEXT = open(os.environ.get("BENCH_TEXT", "/usr/share/common-licenses/GPL-3")).read()
CHUNKS = [TEXT[i:i + 6000] for i in range(0, 48000, 6000)]
PROMPTS = [f"Summarise the following licence text in plain English, as a numbered list of its "
           f"main obligations (about 300 words).\n\n{c}" for c in CHUNKS[:4]] + [
    "Write a well-documented Python module implementing an LRU cache with TTL expiry, thread safety, "
    "and unit tests using unittest. Explain the design briefly first.",
    "Explain how paged attention and prefix caching work in an LLM inference server, with a worked "
    "example of block tables, in about 400 words.",
    "Write a bash script that rotates log files in a directory: keep 7 compressed generations, skip "
    "files open by a process, and log what it did. Include comments.",
    "Compare B-trees and LSM-trees for a write-heavy key-value store. Cover write amplification, read "
    "amplification, compaction and crash recovery. Use headings.",
]

chat_stream([{"role": "user", "content": "Say hello."}], 16, temperature=0, chat_template_kwargs=OFF)


@section("decode")
def _decode():
    for conc, prompts in ((1, PROMPTS[:6]), (4, PROMPTS + PROMPTS[:4])):
        jobs = [lambda p=p: chat_stream([{"role": "user", "content": p}], 400, temperature=0,
                                        chat_template_kwargs=OFF) for p in prompts]
        m0 = metrics(); res, wall = run_conc(jobs, conc); m1 = metrics()
        ok = [r for r in res if r and "error" not in r]
        summary[f"c{conc}"] = {
            "requests": len(res), "errors": len(res) - len(ok),
            "mean_tps_per_req": round(sum(r["tps"] or 0 for r in ok) / max(len(ok), 1), 2),
            "mean_ttft_s": round(sum(r["ttft"] for r in ok) / max(len(ok), 1), 3),
            "agg_tps": round(sum(r["tokens"] for r in ok) / wall, 2), **spec_delta(m0, m1)}
        if conc == 1:
            json.dump([r.get("text") for r in res], open(f"{OUT}/greedy_c1.json", "w"))


def last_number(s):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s or "")
    return nums[-1].replace(",", "").rstrip(".") if nums else None


@section("gsm8k")
def _gsm8k():
    rows = [json.loads(l) for l in open(os.path.join(HERE, "gsm8k_test.jsonl"))][:48]
    jobs = [lambda q=r["question"]: chat_stream(
        [{"role": "user", "content": q + "\nPut the final numeric answer on the last line."}], 2048,
        temperature=1.0, top_p=0.95, top_k=20) for r in rows]
    m0 = metrics(); res, wall = run_conc(jobs, 8); m1 = metrics()
    ok = [(r, row) for r, row in zip(res, rows) if r and "error" not in r]
    correct = sum(last_number(r["text"]) == row["answer"].split("####")[-1].strip().replace(",", "") for r, row in ok)
    summary["gsm8k"] = {"n": len(rows), "errors": len(rows) - len(ok), "correct": correct,
                        "agg_tps": round(sum(r["tokens"] for r, _ in ok) / wall, 2),
                        "mean_tokens": round(sum(r["tokens"] for r, _ in ok) / max(len(ok), 1)),
                        "wall_s": round(wall, 1), **spec_delta(m0, m1)}


@section("json_ok")
def _json():
    r = json.load(post("/v1/chat/completions", {
        "model": MODEL, "temperature": 0, "max_tokens": 200, "chat_template_kwargs": OFF,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": "Return a JSON object with keys city (string), population "
                      "(integer) and landmarks (array of 3 strings) for Paris. JSON only."}]}))
    j = json.loads(r["choices"][0]["message"]["content"])
    summary["json_ok"] = isinstance(j.get("population"), int) and len(j.get("landmarks", [])) == 3


@section("tool_ok")
def _tool():
    r = json.load(post("/v1/chat/completions", {
        "model": MODEL, "temperature": 0, "max_tokens": 300, "chat_template_kwargs": OFF,
        "messages": [{"role": "user", "content": "What's the weather in Boston in celsius?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Current weather",
                   "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                  "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                                  "required": ["city", "unit"]}}}]}))
    tc = r["choices"][0]["message"].get("tool_calls") or []
    args = json.loads(tc[0]["function"]["arguments"]) if tc else {}
    summary["tool_ok"] = bool(tc) and tc[0]["function"]["name"] == "get_weather" and \
        "boston" in args.get("city", "").lower() and args.get("unit") == "celsius"


@section("prompt_logprob_positions")
def _logprobs():
    r = json.load(post("/v1/completions", {"model": MODEL, "prompt": TEXT[24000:35000], "max_tokens": 1,
                                            "temperature": 0, "prompt_logprobs": 1}))
    top = []
    for pos in (r["choices"][0].get("prompt_logprobs") or [])[1:]:
        if not pos:
            top.append(None); continue
        best = max(pos.items(), key=lambda kv: kv[1]["logprob"])
        top.append([best[0], best[1]["logprob"]])
    json.dump(top, open(f"{OUT}/prompt_top1.json", "w"))
    summary["prompt_logprob_positions"] = len(top)


print(json.dumps(summary, indent=1))
