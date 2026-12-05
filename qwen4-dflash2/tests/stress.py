#!/usr/bin/env python3
"""stress.py OUTDIR [--soak-s 1200] [--gsm8k-n 1319] — stress a running Qwen4 server (VLLM_URL, default
http://127.0.0.1:8000; optional VLLM_API_KEY). Needs gsm8k_test.jsonl next to this file (fetch_gsm8k.sh).

Stdlib only. Nothing is stopped or restarted; any other traffic shares the engine while this runs. Phase C
assumes --max-model-len 262144 (its ~270K-token request must be refused): adjust the sizes if you serve more. Phases, each isolated:

  A gsm8k_load   the full GSM8K test set (1319) at c=16, thinking on, T=1.0 top_p 0.95 top_k 20, 2048
                 max tokens (the A/B's sampling at 2x its concurrency). Accuracy, truncation, AL, throughput.
  B soak         SOAK_S seconds of mixed traffic from 16 workers. Every task is checked for exact content,
                 not just HTTP 200: JSON-schema extraction, tool calls (thinking off and on), exact copy of a
                 random word sequence, GSM8K (cycling the test set), and 20K-60K-token needles drawn from a small pool so warm prefix-cache
                 hits land in the middle of batches.
  C long_ctx     needles at ~200K and ~250K tokens (cold, then warm) while 8 workers keep short traffic
                 going, plus a ~270K-token request that must be refused cleanly (HTTP 400), not crash.
  D abort_storm  3 rounds of 32 streaming requests dropped mid-stream, then a health and copy check.

A sampler records KV-cache use, running and waiting requests every 5 s. Metric deltas (preemptions,
spec-decode AL, prefix hits, request outcomes) bracket each phase. Host checks (dmesg Xid, engine log) are
yours to run separately. Writes OUTDIR/results.json and OUTDIR/failures.jsonl.
"""
import itertools, json, os, random, re, socket, string, sys, threading, time, traceback, urllib.error, urllib.parse, urllib.request, uuid

BASE = os.environ.get("VLLM_URL", "http://127.0.0.1:8000").rstrip("/")
if os.environ.get("VLLM_API_KEY"):  # optional; vLLM checks the key on /v1 only
    _op = urllib.request.build_opener()
    _op.addheaders = [("Authorization", "Bearer " + os.environ["VLLM_API_KEY"])]
    urllib.request.install_opener(_op)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
ARGS = sys.argv[2:]
SOAK_S = int(ARGS[ARGS.index("--soak-s") + 1]) if "--soak-s" in ARGS else 1200
GSM_N = int(ARGS[ARGS.index("--gsm8k-n") + 1]) if "--gsm8k-n" in ARGS else 1319
os.makedirs(OUT, exist_ok=True)
OFF = {"enable_thinking": False}
ON = {"enable_thinking": True}
MODEL = json.load(urllib.request.urlopen(BASE + "/v1/models", timeout=30))["data"][0]["id"]
GSM = [json.loads(l) for l in open(os.path.join(HERE, "gsm8k_test.jsonl"))]
FAIL_LOCK = threading.Lock()
FAILS = open(os.path.join(OUT, "failures.jsonl"), "a")
RESULTS = {"model": MODEL, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def save():
    json.dump(RESULTS, open(os.path.join(OUT, "results.json"), "w"), indent=1)


def fail(kind, detail):
    with FAIL_LOCK:
        FAILS.write(json.dumps({"t": time.time(), "kind": kind, **detail})[:4000] + "\n"); FAILS.flush()


# ---------------------------------------------------------------- HTTP

def chat(messages, max_tokens, timeout=1800, **extra):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, **extra}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    except urllib.error.HTTPError as e:
        return {"http": e.code, "body": e.read().decode(errors="replace")[:500], "lat": time.time() - t0}
    except Exception as e:
        return {"http": None, "body": repr(e)[:500], "lat": time.time() - t0}
    ch = r["choices"][0]; msg = ch["message"]
    return {"http": 200, "lat": time.time() - t0, "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "tool_calls": msg.get("tool_calls") or [], "finish": ch.get("finish_reason"),
            "usage": r.get("usage", {})}


METRIC_NAMES = {
    "preempt": "vllm:num_preemptions_total", "acc": "vllm:spec_decode_num_accepted_tokens_total",
    "drafts": "vllm:spec_decode_num_drafts_total", "hits": "vllm:prefix_cache_hits_total",
    "queries": "vllm:prefix_cache_queries_total", "gen": "vllm:generation_tokens_total",
    "prompt": "vllm:prompt_tokens_total"}


def metrics():
    try:
        t = urllib.request.urlopen(BASE + "/metrics", timeout=15).read().decode()
    except Exception as e:
        return {"error": repr(e)}
    def g(name):
        return sum(float(l.rsplit(" ", 1)[1]) for l in t.splitlines()
                   if (l.startswith(name + "{") or l.startswith(name + " ")) and not l.startswith("#"))
    out = {k: g(v) for k, v in METRIC_NAMES.items()}
    for fin in ("stop", "length", "abort", "error"):
        out["req_" + fin] = sum(float(l.rsplit(" ", 1)[1]) for l in t.splitlines()
                                if l.startswith("vllm:request_success_total{") and f'finished_reason="{fin}"' in l)
    for gauge, name in (("kv", "vllm:kv_cache_usage_perc"), ("running", "vllm:num_requests_running"),
                        ("waiting", "vllm:num_requests_waiting")):
        out[gauge] = g(name)
    return out


def delta(m0, m1):
    if "error" in m0 or "error" in m1:
        return {"error": "metrics unavailable"}
    d = {k: round(m1[k] - m0[k], 1) for k in m0 if k not in ("kv", "running", "waiting")}
    d["acceptance_length"] = round(1 + d["acc"] / d["drafts"], 3) if d["drafts"] else None
    d["prefix_hit_rate"] = round(d["hits"] / d["queries"], 3) if d["queries"] else None
    return d


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.stop = threading.Event(); self.rows = []
    def run(self):
        while not self.stop.wait(5):
            m = metrics()
            if "error" not in m:
                self.rows.append((round(time.time()), m["kv"], m["running"], m["waiting"]))
    def summary(self):
        if not self.rows:
            return {}
        return {"kv_max": max(r[1] for r in self.rows), "running_max": max(r[2] for r in self.rows),
                "waiting_max": max(r[3] for r in self.rows), "samples": len(self.rows)}


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 2) if xs else None


def run_pool(jobs, conc):
    res = [None] * len(jobs); idx = [0]; lock = threading.Lock()
    def worker():
        while True:
            with lock:
                i = idx[0]; idx[0] += 1
            if i >= len(jobs):
                return
            try:
                res[i] = jobs[i]()
            except Exception:
                res[i] = {"ok": False, "error": traceback.format_exc(limit=2)[-400:]}
    ths = [threading.Thread(target=worker) for _ in range(conc)]
    t0 = time.time(); [t.start() for t in ths]; [t.join() for t in ths]
    return res, time.time() - t0


# ---------------------------------------------------------------- tasks (each returns {"ok": bool, ...})

def last_number(s):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s or "")
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def t_gsm8k(row, kind="gsm8k"):
    r = chat([{"role": "user", "content": row["question"] + "\nPut the final numeric answer on the last line."}],
             2048, temperature=1.0, top_p=0.95, top_k=20)
    if r["http"] != 200:
        fail(kind, r); return {"ok": False, "http": r["http"], "lat": r["lat"]}
    want = row["answer"].split("####")[-1].strip().replace(",", "")
    ok = last_number(r["content"]) == want
    if not ok and r["finish"] != "length":
        fail(kind, {"want": want, "got": r["content"][-300:]})
    return {"ok": ok, "lat": r["lat"], "trunc": r["finish"] == "length", "tokens": r["usage"].get("completion_tokens", 0)}


FIRST = "Ada Bram Cleo Dmitri Esme Farid Greta Hiro Ines Jonah Kaia Luca Mira Nadia Omar Priya".split()
LAST = "Okafor Lindqvist Moreau Tanaka Haddad Kowalski Reyes Brennan Varga Osei Nakamura Petrov".split()
CITIES = "Lisbon Osaka Nairobi Quito Tallinn Hobart Bergen Cusco Tbilisi Halifax Ghent Hanoi".split()
WORDS = "amber basalt cobalt delta ember fjord granite harbor indigo juniper kestrel lantern meridian".split()


def t_json():
    rng = random.Random()
    rec = {"name": f"{rng.choice(FIRST)} {rng.choice(LAST)}", "age": rng.randint(19, 88),
           "city": rng.choice(CITIES), "tags": rng.sample(WORDS, 3)}
    rec["email"] = rec["name"].lower().replace(" ", ".") + f"{rng.randint(10, 99)}@example.org"
    story = (f"Field note #{rng.randint(1000, 9999)}. We met {rec['name']} at the market in {rec['city']}. "
             f"They mentioned turning {rec['age']} last spring and asked us to write to {rec['email']}. "
             f"Their project keywords, in order, were {rec['tags'][0]}, {rec['tags'][1]} and {rec['tags'][2]}.")
    schema = {"type": "object", "additionalProperties": False,
              "required": ["name", "age", "city", "email", "tags"],
              "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"},
                             "email": {"type": "string"},
                             "tags": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3}}}
    r = chat([{"role": "user", "content": "Extract the person's details from this note as JSON.\n\n" + story}],
             300, temperature=0, chat_template_kwargs=OFF,
             response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": schema, "strict": True}})
    if r["http"] != 200:
        fail("json", r); return {"ok": False, "http": r["http"], "lat": r["lat"]}
    try:
        j = json.loads(r["content"])
        ok = (j["name"] == rec["name"] and j["age"] == rec["age"] and j["city"] == rec["city"]
              and j["email"] == rec["email"] and [t.lower() for t in j["tags"]] == rec["tags"])
    except Exception:
        ok = False
    if not ok:
        fail("json", {"want": rec, "got": r["content"][:400], "reasoning_chars": len(r["reasoning"])})
    return {"ok": ok, "lat": r["lat"]}


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                         "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]}}},
         {"type": "function", "function": {"name": "get_time", "description": "Current local time in a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def t_tool(thinking):
    rng = random.Random(); city = rng.choice(CITIES)
    if rng.random() < 0.5:
        unit = rng.choice(["celsius", "fahrenheit"])
        q, want = f"What's the weather in {city} right now, in {unit}?", ("get_weather", {"city": city, "unit": unit})
    else:
        q, want = f"What time is it in {city} at the moment?", ("get_time", {"city": city})
    kind = "tool_think" if thinking else "tool"
    r = chat([{"role": "user", "content": q}], 2048 if thinking else 300, temperature=0,
             chat_template_kwargs=ON if thinking else OFF, tools=TOOLS)
    if r["http"] != 200:
        fail(kind, r); return {"ok": False, "http": r["http"], "lat": r["lat"]}
    try:
        tc = r["tool_calls"][0]["function"]; args = json.loads(tc["arguments"])
        ok = (tc["name"] == want[0] and city.lower() in args.get("city", "").lower()
              and all(args.get(k) == v for k, v in want[1].items() if k != "city"))
    except Exception:
        ok = False
    if not ok:
        fail(kind, {"q": q, "tool_calls": r["tool_calls"], "content": r["content"][:300], "finish": r["finish"]})
    return {"ok": ok, "lat": r["lat"]}


COPY_VOCAB = FIRST + CITIES + WORDS + "apple river candle meadow pocket violin saddle copper tunnel orchard".split()


def t_copy():
    # Plain words plus one number: a dash-grouped random string reads as a licence key and gets refused.
    w = random.sample(COPY_VOCAB, 14)
    s = " ".join(w[:7] + [str(random.randint(100000, 999999))] + w[7:])
    r = chat([{"role": "user", "content": f"Repeat this sequence of words exactly, with nothing else:\n{s}"}], 200,
             temperature=0, chat_template_kwargs=OFF)
    if r["http"] != 200:
        fail("copy", r); return {"ok": False, "http": r["http"], "lat": r["lat"]}
    ok = s in r["content"]
    if not ok:
        fail("copy", {"want": s, "got": r["content"][:300]})
    return {"ok": ok, "lat": r["lat"]}


VOCAB = "the of and to in is was for on that with as by at from his her an were which this be are or had".split()


def haystack(words, seed, ncodes=4):
    rng = random.Random(seed)
    codes = [f"{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(1000, 9999)}" for _ in range(ncodes)]
    parts = []
    for i in range(ncodes + 1):
        parts.append(" ".join(rng.choice(VOCAB) for _ in range(words // (ncodes + 1))))
        if i < ncodes:
            parts.append(f"\nSECRET CODE {i + 1} IS {codes[i]}.\n")
    q = f"\n\nList SECRET CODE 1 through {ncodes} in order, one per line as 'N: CODE'. Nothing else."
    return "".join(parts) + q, codes


POOL = [haystack(w, 1000 + i) for i, w in enumerate((20000, 32000, 45000, 60000))]


def t_needle(salted, prompt=None, codes=None, kind="needle", timeout=1800):
    if prompt is None:
        prompt, codes = random.choice(POOL)
    extra = {"cache_salt": uuid.uuid4().hex} if salted else {}
    r = chat([{"role": "user", "content": prompt}], 120, timeout=timeout, temperature=0,
             chat_template_kwargs=OFF, **extra)
    if r["http"] != 200:
        fail(kind, {k: r[k] for k in ("http", "body", "lat")}); return {"ok": False, "http": r["http"], "lat": r["lat"]}
    got = sum(c in r["content"] for c in codes)
    ok = got == len(codes)
    if not ok:
        fail(kind, {"salted": salted, "recall": f"{got}/{len(codes)}", "got": r["content"][:300],
                    "prompt_tokens": r["usage"].get("prompt_tokens")})
    return {"ok": ok, "lat": r["lat"], "prompt_tokens": r["usage"].get("prompt_tokens"),
            "cached": (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")}


MIX = [("json", 3, t_json), ("tool", 3, lambda: t_tool(False)), ("tool_think", 2, lambda: t_tool(True)),
       ("copy", 3, t_copy), ("gsm8k", 2, None), ("needle_warm", 1, lambda: t_needle(False)),
       ("needle_cold", 1, lambda: t_needle(True))]


def mixed_worker(stop, tally, lock, gsm_iter):
    kinds = [k for k, w, _ in MIX for _ in range(w)]
    fns = {k: f for k, _, f in MIX}
    while not stop.is_set():
        k = random.choice(kinds)
        try:
            if k == "gsm8k":
                with lock:
                    row = next(gsm_iter)
                r = t_gsm8k(row, "soak_gsm8k")
            else:
                r = fns[k]()
        except Exception:
            r = {"ok": False, "error": traceback.format_exc(limit=2)[-300:]}
            fail(k, {"exception": r["error"]})
        with lock:
            tally.setdefault(k, []).append(r)


def summarize(tally):
    out = {}
    for k, rs in sorted(tally.items()):
        lat = [r["lat"] for r in rs if "lat" in r]
        out[k] = {"n": len(rs), "ok": sum(bool(r.get("ok")) for r in rs),
                  "http_err": sum(1 for r in rs if "http" in r and r["http"] != 200),
                  "trunc": sum(bool(r.get("trunc")) for r in rs),
                  "p50": pct(lat, 0.5), "p95": pct(lat, 0.95), "max": round(max(lat), 1) if lat else None}
    return out


def phase(name):
    def wrap(fn):
        print(f"[{time.strftime('%H:%M:%S')}] {name} start", flush=True)
        m0 = metrics(); smp = Sampler(); smp.start(); t0 = time.time()
        try:
            res = fn()
        except Exception:
            res = {"error": traceback.format_exc(limit=3)[-800:]}
        smp.stop.set(); m1 = metrics()
        RESULTS[name] = {"wall_s": round(time.time() - t0, 1), **(res or {}), "gauges": smp.summary(),
                         "metrics_delta": delta(m0, m1)}
        save()
        print(f"[{time.strftime('%H:%M:%S')}] {name} done: {json.dumps(RESULTS[name])[:600]}", flush=True)
    return wrap


def health():
    try:
        return urllib.request.urlopen(BASE + "/health", timeout=15).status == 200
    except Exception:
        return False


# ---------------------------------------------------------------- phases

@phase("A_gsm8k_load")
def _a():
    rows = GSM[:GSM_N]
    res, wall = run_pool([lambda row=row: t_gsm8k(row) for row in rows], 16)
    toks = sum(r.get("tokens", 0) for r in res)
    return {"n": len(rows), "correct": sum(bool(r.get("ok")) for r in res),
            "truncated": sum(bool(r.get("trunc")) for r in res),
            "http_err": sum(1 for r in res if "http" in r and r["http"] != 200),
            "agg_gen_tps": round(toks / wall, 1), "p95_lat": pct([r["lat"] for r in res if "lat" in r], 0.95)}


@phase("B_soak")
def _b():
    for p, codes in POOL:  # prime the warm pool once
        t_needle(False, p, codes, kind="needle_prime")
    stop = threading.Event(); tally = {}; lock = threading.Lock(); gsm_iter = itertools.cycle(GSM)
    ths = [threading.Thread(target=mixed_worker, args=(stop, tally, lock, gsm_iter)) for _ in range(16)]
    [t.start() for t in ths]; time.sleep(SOAK_S); stop.set(); [t.join() for t in ths]
    return {"soak_s": SOAK_S, "tasks": summarize(tally)}


@phase("C_long_ctx")
def _c():
    stop = threading.Event(); tally = {}; lock = threading.Lock(); gsm_iter = itertools.cycle(GSM[::-1])
    bg = [threading.Thread(target=mixed_worker, args=(stop, tally, lock, gsm_iter)) for _ in range(8)]
    [t.start() for t in bg]
    out = {}
    try:
        for words in (200000, 250000):
            p, codes = haystack(words, 77 + words, ncodes=8)
            out[f"{words}_cold"] = t_needle(True, p, codes, kind=f"long{words}_cold", timeout=3600)
            out[f"{words}_prime"] = t_needle(False, p, codes, kind=f"long{words}_prime", timeout=3600)
            out[f"{words}_warm"] = t_needle(False, p, codes, kind=f"long{words}_warm", timeout=3600)
        p, codes = haystack(270000, 5, ncodes=2)
        r = chat([{"role": "user", "content": p}], 50, timeout=600, temperature=0, chat_template_kwargs=OFF)
        out["over_limit"] = {"http": r["http"], "lat": round(r["lat"], 1), "body": (r.get("body") or "")[:200],
                             "ok": r["http"] == 400 and health()}
    finally:
        stop.set(); [t.join() for t in bg]
    out["background"] = summarize(tally)
    return out


def drop_stream(max_tokens=2000, read_chunks=15):
    body = json.dumps({"model": MODEL, "max_tokens": max_tokens, "stream": True, "temperature": 0.7,
                       "chat_template_kwargs": ON,
                       "messages": [{"role": "user", "content": "Write a long, detailed essay on the history of "
                                     f"bridges. Seed {uuid.uuid4().hex[:8]}."}]}).encode()
    u = urllib.parse.urlsplit(BASE)
    auth = f"Authorization: Bearer {os.environ['VLLM_API_KEY']}\r\n" if os.environ.get("VLLM_API_KEY") else ""
    s = socket.create_connection((u.hostname, u.port or 80), timeout=120)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
              + f"{auth}Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
    got = 0
    while got < read_chunks:
        b = s.recv(4096)
        if not b:
            break
        got += b.count(b"data:")
    s.close()
    return {"ok": got >= read_chunks, "chunks": got}


@phase("D_abort_storm")
def _d():
    rounds = []
    for _ in range(3):
        res, wall = run_pool([drop_stream for _ in range(32)], 32)
        rounds.append({"dropped": sum(bool(r.get("ok")) for r in res), "wall_s": round(wall, 1)})
        time.sleep(3)
    copies, _ = run_pool([t_copy for _ in range(16)], 16)
    return {"rounds": rounds, "health_after": health(), "copy_after": f"{sum(r['ok'] for r in copies)}/16"}


RESULTS["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
RESULTS["health_end"] = health()
save()
print(json.dumps(RESULTS, indent=1))
