"""cc-pV6Z frozen-core rows for more molecules, ORCA 6.1.1, serial,
conventional MP2 with ORCA's default frozen core. Merges `<molecule>|6`
(`hf`, `mp2_fc`) into rungs.json; rows already there are kept."""
import json, os, re, subprocess, sys
# The ORCA 6.1.1 executable: $ORCA, else `orca` on the PATH.
ORCA = os.environ.get("ORCA", "orca")
MOLECULES = {
    "He": "He 0 0 0",
    "BH": "B 0 0 0\nH 0 0 1.232",
    "Ar": "Ar 0 0 0",
    "HCl": "H 0 0 0\nCl 0 0 1.275",
    "N2": "N 0 0 0\nN 0 0 1.098",
    "CO": "C 0 0 0\nO 0 0 1.128",
    "F2": "F 0 0 0\nF 0 0 1.412",
}
for name, geom in MOLECULES.items():
    rungs = json.load(open(sys.argv[1]))
    stem = f"{name}_ccpV6Z_FrozenCore"
    open(stem + ".inp", "w").write(
        f"! RHF MP2 cc-pV6Z VeryTightSCF FrozenCore\n%maxcore 9000\n* xyz 0 1\n{geom}\n*\n")
    out = subprocess.run([ORCA, stem + ".inp"], capture_output=True, text=True).stdout
    open(stem + ".out", "w").write(out)
    hf = re.findall(r"Total Energy\s+:\s+(-?\d+\.\d+) Eh", out)
    mp2 = re.findall(r"MP2 CORRELATION ENERGY\s+:\s+(-?\d+\.\d+) Eh", out)
    if not hf or not mp2:
        print(name, "failed:", out[-200:].replace("\n", " | "), flush=True)
        continue
    frozen = re.findall(r"Frozen core orbitals\s+\.\.\.\s+(\S+)|NFrozenCore\s+\.\.\.\s+(\d+)", out)
    rungs[f"{name}|6"] = {**rungs.get(f"{name}|6", {}), "hf": float(hf[-1]), "mp2_fc": float(mp2[-1])}
    print(name, rungs[f"{name}|6"], "frozen:", frozen[:2], flush=True)
    json.dump(rungs, open(sys.argv[1], "w"), indent=1)
