"""For each consumer release (SYNCS.ARRIVE.TRANS64.A1T0) in a SASS dump, check whether some instruction after the
last LDS/LDSM of its k-block waits on every scoreboard that the k-block's shared-memory loads set (or is a
MEMBAR/FENCE that the arrive waits on). Control-bit layout assumed: Volta-through-Hopper (hi word >> 41)."""
import re, sys
for path in sys.argv[1:]:
    lines = open(path).read().splitlines(); ins = []
    for i, l in enumerate(lines):
        m = re.search(r"/\*([0-9a-f]{4,})\*/\s+(.*?;)\s+/\* (0x[0-9a-f]+) \*/", l)
        if not m: continue
        c = int(re.search(r"/\* (0x[0-9a-f]+) \*/", lines[i + 1]).group(1), 16) >> 41
        op = re.sub(r"^@!?U?P\w+ ", "", " ".join(m.group(2).split()))
        ins.append((op, (c >> 5) & 7, (c >> 11) & 0x3f))
    n = drained = fenced = 0; prev = 0
    for k, (op, wb, wm) in enumerate(ins):
        if not op.startswith("SYNCS.ARRIVE.TRANS64.A1T0"): continue
        seg = ins[prev:k]; prev = k + 1; n += 1
        lds = [j for j, s in enumerate(seg) if s[0].startswith("LDS")]
        last = lds[-1] if lds else -1
        need = 0
        for j in lds: need |= (1 << seg[j][1]) if seg[j][1] != 7 else 0
        tail = seg[last + 1:]
        if any(t[0].startswith(("MEMBAR", "FENCE")) for t in tail): fenced += 1
        elif need and any((t[2] & need) == need for t in tail) or (need and (wm & need) == need): drained += 1
    print(f"{path.split('/')[-1]} releases={n} drained_by_scoreboard_wait={drained} membar_fence={fenced}")
