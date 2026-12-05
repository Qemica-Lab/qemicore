"""cc-pV6Z rung energies with ORCA 6.1.1 (PySCF 2.13 has no cc-pV6Z).

RHF and conventional MP2, all electrons correlated and with the 1s cores
frozen. One neon cc-pV5Z run first, against PySCF's, as a check that the two
programs give the same numbers. Merges `<molecule>|6` into rungs.json.
"""
import json, os, re, subprocess, sys
# The ORCA 6.1.1 executable: $ORCA, else `orca` on the PATH.
ORCA = os.environ.get("ORCA", "orca")
# Water needed %maxcore 9000 (6000 is short of the 6569 MB its MP2 asks for)
# and was run so; N2 and CO were not run.
MOLECULES = {
    "H2": "H 0 0 0\nH 0 0 0.741",
    "Ne": "Ne 0 0 0",
    "HF": "H 0 0 0\nF 0 0 0.917",
    "H2O": "O 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467",
}
def run(name, geom, basis, frozen):
    core = "FrozenCore" if frozen else "NoFrozenCore"
    text = f"! RHF MP2 {basis} VeryTightSCF {core}\n%maxcore 6000\n* xyz 0 1\n{geom}\n*\n"
    stem = f"{name}_{basis}_{core}".replace("-", "")
    open(stem + ".inp", "w").write(text)
    out = subprocess.run([ORCA, stem + ".inp"], capture_output=True, text=True).stdout
    open(stem + ".out", "w").write(out)
    hf = float(re.findall(r"Total Energy\s+:\s+(-?\d+\.\d+) Eh", out)[-1])
    mp2 = float(re.findall(r"MP2 CORRELATION ENERGY\s+:\s+(-?\d+\.\d+) Eh", out)[-1])
    return hf, mp2
rungs = json.load(open(sys.argv[1]))
hf, ae = run("Ne", MOLECULES["Ne"], "cc-pV5Z", False)
_, fc = run("Ne", MOLECULES["Ne"], "cc-pV5Z", True)
ref = rungs["Ne|5"]
print("check Ne cc-pV5Z ORCA - PySCF:", hf - ref["hf"], ae - ref["mp2_ae"], fc - ref["mp2_fc"], flush=True)
for name, geom in MOLECULES.items():
    hf, ae = run(name, geom, "cc-pV6Z", False)
    fc = ae if name == "H2" else run(name, geom, "cc-pV6Z", True)[1]
    rungs[f"{name}|6"] = {"hf": hf, "mp2_ae": ae, "mp2_fc": fc}
    print(name, rungs[f"{name}|6"], flush=True)
    json.dump(rungs, open(sys.argv[1], "w"), indent=1)
