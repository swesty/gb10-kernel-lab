"""Group a pytest junit.xml's failures and errors by file and by normalised message.
  python3 junit_triage.py results/moe-all-077/junit.xml"""
import collections, re, sys
import xml.etree.ElementTree as ET
r = ET.parse(sys.argv[1]).getroot()
byfile, msgs, ex, status = collections.Counter(), collections.Counter(), {}, collections.Counter()
for tc in r.iter("testcase"):
    f = tc.get("classname").split(".")[-1]
    st = "passed"
    for kind in ("failure", "error", "skipped"):
        e = tc.find(kind)
        if e is None:
            continue
        st = kind
        if kind == "skipped":
            continue
        m = (e.get("message") or "").split("\n")[0]
        m = re.sub(r"0x[0-9a-f]+|\d+", "N", m)[:160]
        byfile[(f, kind)] += 1
        msgs[(kind, m)] += 1
        ex.setdefault((kind, m), f"{f}::{tc.get('name')}")
    status[(f, st)] += 1
print("BY FILE (failure/error)")
for k, v in byfile.most_common():
    print(f"  {v:4} {k[1]:7} {k[0]}  (passed in file: {status[(k[0], 'passed')]})")
print("BY MESSAGE")
for k, v in msgs.most_common(30):
    print(f"  {v:4} {k[0]:7} {k[1]}\n         e.g. {ex[k]}")
