#!/usr/bin/env python3
"""stress_metrics.py RESULTS_JSON PROM_URL [--window NAME START END ...] — per-request token performance
for each stress.py phase, read from vLLM's own histograms in Prometheus (stdlib only, run anywhere).

Phase windows come from results.json (`started` plus each phase's `wall_s`, in run order). Extra windows can
be given as ISO-8601 UTC pairs, e.g. a quiet production window to compare against. For each window it reads
the server's vLLM histograms at the window's start and end (instant queries, so the latest scrape at or
before each instant) and diffs them. PROM_SELECTOR (env, default empty) adds label matchers so only this
server's series are summed, e.g. PROM_SELECTOR='job="vllm",instance="spark:8000"'. A window shorter than
about two scrape intervals is reported but flagged `coarse` (assumes a 30 s scrape interval).

Per window:
  requests, generated / prompt tokens and their rates over the window
  TTFT            vllm:time_to_first_token_seconds (p50 / p95 / mean)
  decode tok/s    per request = 1 / vllm:request_time_per_output_token_seconds; p50 is the median request,
                  p5 is the slowest 5% (from the TPOT p95); `mean_tok_weighted` = sum(generated tokens) /
                  sum(decode time). With DFlash2 one engine step emits several tokens, so this is the speed a
                  client sees, not a per-step latency.
  queue / prefill vllm:request_queue_time_seconds, vllm:request_prefill_time_seconds (p50 / p95)
  exact           for stress.py phases: token totals, rates, prefix-hit rate and AL from the script's own
                  /metrics deltas, which have exact phase edges. Prefer these to the Prometheus totals.
Quantiles interpolate linearly inside buckets, as Prometheus's histogram_quantile does, except that a
quantile inside the lowest bucket is reported as "<le": vLLM's buckets start at 10 ms for time per output
token (so ">100" tok/s) and 300 ms for queue and prefill, and interpolating below that invents a value.
"""
import json, os, sys, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone

ARGS = sys.argv[1:]
RES = json.load(open(ARGS[0]))
if len(ARGS) < 2 or ARGS[1].startswith("--"):
    sys.exit(__doc__)
PROM = ARGS[1].rstrip("/")
SEL = os.environ.get("PROM_SELECTOR", "").strip().strip(",")
HISTS = ["time_to_first_token_seconds", "request_time_per_output_token_seconds", "request_queue_time_seconds",
         "request_prefill_time_seconds", "request_decode_time_seconds", "request_generation_tokens",
         "request_prompt_tokens", "e2e_request_latency_seconds"]


def iso(t):
    return datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def instant(t):
    q = "{%s}" % ",".join(filter(None, ['__name__=~"vllm:(%s)_(bucket|sum|count)"' % "|".join(HISTS), SEL]))
    url = f"{PROM}/api/v1/query?" + urllib.parse.urlencode({"query": q, "time": t.timestamp()})
    out = {}
    for s in json.load(urllib.request.urlopen(url, timeout=30))["data"]["result"]:
        m = s["metric"]; key = (m["__name__"], m.get("le"))
        out[key] = out.get(key, 0.0) + float(s["value"][1])  # sum across engines / label sets
    return out


def quantile(buckets, q):
    """buckets: sorted [(le, cumulative count)] including +Inf."""
    total = buckets[-1][1]
    if total <= 0:
        return None
    rank = q * total; prev_le, prev_c = 0.0, 0.0
    if buckets[0][1] >= rank:
        return f"<{buckets[0][0]:g}"  # inside the lowest bucket: the histogram cannot resolve it
    for le, c in buckets:
        if c >= rank:
            if le == float("inf"):
                return prev_le
            return prev_le + (le - prev_le) * ((rank - prev_c) / (c - prev_c) if c > prev_c else 0)
        prev_le, prev_c = le, c
    return prev_le


def window(name, t0, t1):
    a, b = instant(t0), instant(t1)
    d = {k: b.get(k, 0.0) - a.get(k, 0.0) for k in b}
    def hist(h):
        bk = sorted(((float(le), v) for (n, le), v in d.items() if n == f"vllm:{h}_bucket"), key=lambda x: x[0])
        return bk, d.get((f"vllm:{h}_sum", None), 0.0), d.get((f"vllm:{h}_count", None), 0.0)
    secs = (t1 - t0).total_seconds()
    out = {"window": f"{t0:%H:%M:%S}–{t1:%H:%M:%S} UTC", "seconds": round(secs), "coarse": secs < 75}
    _, gen, n = hist("request_generation_tokens")
    _, prompt, _ = hist("request_prompt_tokens")
    out.update(requests=int(n), gen_tokens=int(gen), prompt_tokens=int(prompt),
               gen_tok_per_s=round(gen / secs, 1), prompt_tok_per_s=round(prompt / secs, 1))
    for h, label in (("time_to_first_token_seconds", "ttft_s"), ("request_queue_time_seconds", "queue_s"),
                     ("request_prefill_time_seconds", "prefill_s"), ("e2e_request_latency_seconds", "e2e_s")):
        bk, s, c = hist(h)
        out[label] = {"p50": r3(quantile(bk, .5)), "p95": r3(quantile(bk, .95)), "mean": r3(s / c if c else None)}
    bk, _, _ = hist("request_time_per_output_token_seconds")
    _, dec_s, _ = hist("request_decode_time_seconds")
    out["decode_tok_s"] = {"p50": speed(quantile(bk, .5)), "p5": speed(quantile(bk, .95)),
                           "mean_tok_weighted": r1(gen / dec_s if dec_s else None)}
    exact = RES.get(name, {}).get("metrics_delta") if isinstance(RES.get(name), dict) else None
    if exact and "gen" in exact:  # stress.py's own /metrics deltas: exact phase edges, no scrape alignment
        wall = RES[name]["wall_s"]
        out["exact"] = {"gen_tokens": int(exact["gen"]), "prompt_tokens": int(exact["prompt"]),
                        "gen_tok_per_s": round(exact["gen"] / wall, 1),
                        "prompt_tok_per_s": round(exact["prompt"] / wall, 1),
                        "prefix_hit_rate": exact.get("prefix_hit_rate"),
                        "acceptance_length": exact.get("acceptance_length")}
    return name, out


def r1(x):
    return None if x is None else round(x, 1)


def r3(x):
    return x if x is None or isinstance(x, str) else round(x, 3)


def speed(tpot):
    if tpot is None:
        return None
    if isinstance(tpot, str):  # "<0.01" s/token -> ">100" tok/s
        return f">{1 / float(tpot[1:]):g}"
    return round(1 / tpot, 1)


wins = []
t = iso(RES["started"])
for k, v in RES.items():
    if isinstance(v, dict) and "wall_s" in v:
        wins.append((k, t, t + timedelta(seconds=v["wall_s"]))); t = wins[-1][2]
if "--window" in ARGS:
    rest = ARGS[ARGS.index("--window") + 1:]
    if len(rest) % 3:
        sys.exit("--window takes NAME START END triples")
    wins += [(rest[i], iso(rest[i + 1]), iso(rest[i + 2])) for i in range(0, len(rest), 3)]
print(json.dumps(dict(window(*w) for w in wins), indent=1))
