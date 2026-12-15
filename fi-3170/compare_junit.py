"""Compare per-test outcomes of two per-file junit directories (e.g. sm_121 vs sm_120).
  python3 compare_junit.py results/moe-perfile-077 results/moe-perfile-077-sm120"""
import collections, glob, re, sys
import xml.etree.ElementTree as ET

def load(d):
    out = {}
    for f in glob.glob(f"{d}/junit-test_*.xml"):
        for tc in ET.parse(f).getroot().iter("testcase"):
            key = f"{tc.get('classname').split('.')[-1]}::{tc.get('name')}"
            st, msg = "passed", ""
            for kind in ("failure", "error", "skipped"):
                e = tc.find(kind)
                if e is not None:
                    st, msg = kind, re.sub(r"\s+", " ", (e.get("message") or "").split("\n")[0])[:110]
                    break
            out[key] = (st, msg)
    return out

a, b = load(sys.argv[1]), load(sys.argv[2])
na, nb = sys.argv[1].rstrip("/").split("/")[-1], sys.argv[2].rstrip("/").split("/")[-1]
print(na, collections.Counter(s for s, _ in a.values())); print(nb, collections.Counter(s for s, _ in b.values()))
diff = collections.defaultdict(list)
for k in sorted(set(a) | set(b)):
    sa, sb = a.get(k, ("absent", ""))[0], b.get(k, ("absent", ""))[0]
    if sa != sb:
        diff[(sa, sb)].append((k, a.get(k, ("", ""))[1] or b.get(k, ("", ""))[1]))
for (sa, sb), items in sorted(diff.items()):
    print(f"\n{na}={sa} / {nb}={sb}: {len(items)}")
    for k, m in items[:40]:
        print(f"  {k}  | {m}")
