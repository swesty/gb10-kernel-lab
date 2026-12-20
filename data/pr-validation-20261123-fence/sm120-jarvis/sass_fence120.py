"""For every MTP prefill kernel in a b12x compile cache: extract the fatbin, disassemble it, and for each consumer
release (plain SYNCS.ARRIVE.TRANS64.A1T0) report what sits between the last LDS/LDSM of its k-block and the arrive.
A release counts as fenced when a FENCE.* or MEMBAR.* instruction comes after that last shared-memory load."""
import collections, glob, os, re, struct, subprocess, sys
root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for js in sorted(glob.glob(root + "/**/*.json", recursive=True)):
    txt = open(js).read()
    if "MTPPrefill" not in txt and "mtp_feedback" not in txt:
        continue
    o_path = js[:-5] + ".o"
    if not os.path.exists(o_path):
        continue
    blob = open(o_path, "rb").read(); o = blob.find(bytes.fromhex("50ed55ba"))
    _, _, hs, fs = struct.unpack_from("<IHHQ", blob, o)
    name = os.path.basename(js)[:12]
    fb = f"{out}/{name}.fatbin"; open(fb, "wb").write(blob[o:o + hs + fs])
    sass = subprocess.run(["cuobjdump", "-sass", fb], capture_output=True, text=True).stdout
    open(f"{out}/{name}.sass", "w").write(sass)
    arch = sorted(set(re.findall(r"arch = (sm_\w+)", sass)))
    L = re.findall(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;", sass)
    fenced, kinds, prev, n = 0, collections.Counter(), 0, 0
    for i, (a, op) in enumerate(L):
        if "SYNCS.ARRIVE.TRANS64.A1T0" not in op:
            continue
        seg = L[prev:i]; prev = i + 1; n += 1
        last_ld = max([k for k, (_, x) in enumerate(seg) if re.match(r"(@!?U?P\d+ )?LDS", x)], default=-1)
        tail = [re.sub(r"^@!?U?P\d+ ", "", x).split()[0] for _, x in seg[last_ld + 1:]]
        f = [t for t in tail if t.startswith(("FENCE", "MEMBAR"))]
        if f:
            fenced += 1; kinds[" + ".join(f)] += 1
    spec = re.findall(r"\(\d+, \d+, \d+[^)]*\)", txt)[:1]
    print(f"{name} arch={arch} instrs={len(L)} consumer_releases={n} fenced_after_last_load={fenced} fence_kinds={dict(kinds)} spec={spec}")
