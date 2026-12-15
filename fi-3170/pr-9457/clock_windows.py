"""Per run window in clock-windows.txt, the SM clock, power and temperature nvidia-smi sampled every 200 ms
(clock-sample.csv) while the GPU was busy (utilization >= 50%), next to the run's cold/hot time.
  python3 clock_windows.py <dir with clock-sample.csv, clock-windows.txt and the r5-* runs>"""
import csv, datetime, json, sys
R = sys.argv[1]
rows = []
for r in csv.reader(open(f"{R}/clock-sample.csv")):
    try:
        t = datetime.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
        rows.append((t, float(r[1]), float(r[2]), float(r[3]), float(r[4])))
    except Exception:
        pass
for line in open(f"{R}/clock-windows.txt"):
    label, s, e, rc = line.split(); s, e = float(s), float(e)
    busy = [x for x in rows if s <= x[0] <= e and x[1] >= 50]
    try:
        r = [x for x in json.load(open(f"{R}/{label}/results.json"))["results"] if "cold_us" in x][0]
        t = f"cold={r['cold_us']:.0f} us hot={r['hot_us']:.0f} us"
    except Exception as exc:
        t = f"no result ({exc})"
    if not busy:
        print(f"{label:12} {rc} {t} | no busy samples"); continue
    clk = sorted(x[2] for x in busy); pw = sorted(x[3] for x in busy)
    print(f"{label:12} {rc} {t} | {len(busy)} busy samples: SM clock median {clk[len(clk)//2]:.0f} MHz "
          f"(min {clk[0]:.0f}, max {clk[-1]:.0f}), power median {pw[len(pw)//2]:.1f} W (max {pw[-1]:.1f}), "
          f"temp max {max(x[4] for x in busy):.0f} C")
