"""Per copy and backend, from an ncu --csv --page raw export of placement_probe.py --ncu (kernels renamed to their
NVTX range <backend>_c<copy>_l<k>): kernel time, SM clock, DRAM bytes read (lts__d_sectors_fill_sysmem x 32 B),
written, L2 hit rate, and the bandwidth those imply. Medians over the launches of each copy.
  python3 ncu_placement.py <place-raw.csv>"""
import csv, re, statistics, sys
from collections import defaultdict
rows = list(csv.reader(open(sys.argv[1])))
hdr = rows[0]; data = rows[2:]  # row 1 holds units
col = {h: i for i, h in enumerate(hdr)}
name_col = next(c for c in ("Kernel Name", "Function Name") if c in col)
g = defaultdict(list)
for r in data:
    m = re.match(r"(b12x|cudnn)_c(\d+)_l(\d+)", r[col[name_col]])
    if not m:
        continue
    f = lambda k: float(r[col[k]].replace(",", ""))
    g[(m.group(1), int(m.group(2)))].append(dict(
        t_us=f("gpu__time_duration.sum") / 1e3, clk=f("sm__cycles_elapsed.avg.per_second") / 1e9,
        rd=f("lts__d_sectors_fill_sysmem.sum") * 32 / 1e6, wr=f("lts__t_sectors_aperture_sysmem_op_write.sum") * 32 / 1e6,
        hit=f("lts__t_sector_hit_rate.pct")))
print("| backend | copy | time us | SM clock GHz | DRAM read MB | DRAM write MB | L2 hit % | read GB/s | launches |")
print("|---|---|---|---|---|---|---|---|---|")
summary = defaultdict(list)
for (be, c), v in sorted(g.items()):
    med = {k: statistics.median(x[k] for x in v) for k in v[0]}
    summary[be].append((med["t_us"], med["rd"], med["clk"]))
    print(f"| {be} | {c} | {med['t_us']:.1f} | {med['clk']:.2f} | {med['rd']:.1f} | {med['wr']:.1f} | {med['hit']:.1f} | {med['rd'] / med['t_us'] * 1e3:.0f} | {len(v)} |")
for be, v in summary.items():
    ts, rds, clks = zip(*v)
    n = len(ts); mt, mr = statistics.mean(ts), statistics.mean(rds)
    cov = sum((a - mt) * (b - mr) for a, b in zip(ts, rds)) / n
    sd = (statistics.pstdev(ts) * statistics.pstdev(rds)) or float("nan")
    print(f"\n{be}: time {min(ts):.0f}..{max(ts):.0f} us, DRAM read {min(rds):.0f}..{max(rds):.0f} MB, clock {min(clks):.2f}..{max(clks):.2f} GHz, corr(time, bytes) = {cov / sd:.2f}")
