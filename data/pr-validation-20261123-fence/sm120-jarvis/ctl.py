import re, sys
# Decode Volta+ control bits (hi word >> 41): stall[3:0] yield[4] wrbar[7:5] rdbar[10:8] waitmask[16:11] reuse[20:17]
path, lo_addr, hi_addr = sys.argv[1], int(sys.argv[2], 16), int(sys.argv[3], 16)
lines = open(path).read().splitlines()
for i, l in enumerate(lines):
    m = re.search(r"/\*([0-9a-f]{4,})\*/\s+(.*?;)\s+/\* (0x[0-9a-f]+) \*/", l)
    if not m: continue
    a = int(m.group(1), 16)
    if not (lo_addr <= a <= hi_addr): continue
    hi = int(re.search(r"/\* (0x[0-9a-f]+) \*/", lines[i + 1]).group(1), 16)
    c = hi >> 41
    wb, rb, wm = (c >> 5) & 7, (c >> 8) & 7, (c >> 11) & 0x3f
    f = lambda b: "-" if b == 7 else str(b)
    print(f"{m.group(1)}  wr_sb={f(wb)} rd_sb={f(rb)} wait={[k for k in range(6) if wm >> k & 1]} stall={c & 15}  {' '.join(m.group(2).split())}")
