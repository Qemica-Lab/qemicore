"""Energy fit and distribution distances for the runs `runall.py` leaves in its work directory."""
import json, sys, runpy, io, contextlib
from pathlib import Path
import numpy as np
steps = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "1,2,4,8").split(",")]
sys.argv = ["ref.py"]
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(Path(__file__).with_name("ref.py")))
fit, ideal, E0 = ns["fit"], ns["ideal"], ns["E"][0]
for st in steps:
    q = np.zeros(256)
    for r in json.load(open(f"sim{st}.json"))["data"]["samples"]["counts"]: q[r["index"]] = r["count"]
    for name, c in [("qemicore", q)] + [(k, np.array(json.load(open(f"counts-{k}-{st}.json")), float)) for k in ("aer", "statevector", "native")]:
        p = c / c.sum()
        print(f"steps={st} {name:12s} dE={fit(c) - E0:+.2e} TV_vs_exact={0.5*np.abs(p - ideal).sum():.4f} TV_vs_qemicore={0.5*np.abs(p - q/q.sum()).sum():.4f}")
