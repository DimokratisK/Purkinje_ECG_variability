#!/usr/bin/env python3
"""
retime_sites.py -- a new run folder that differs from an existing one only in the start times of named stimulus
                   sites, e.g. MedalCare-XL's healthy timing (Gillette et al. 2023, Table 1): the five fascicular
                   sites fire together and the RV moderator band site later (0-10 ms).

What it does
  Reads the run folder's solver XML (--from, the one solver_*.xml in it), finds its stimulus domains by the site name
  that opens each domain's comment (LV_sept, LV_ant, LV_post, RV_mod, RV_sept), and writes --to with
    solver_*.xml   the same file with the <Start_time> of each --start site changed, the "fires N ms after LV onset"
                   of every stimulus comment brought in line, and one header line naming the change
    every file the XML needs (the mesh, the TP06 files, the electrode files), copied byte for byte
    retime_report.txt
  Nothing else in the XML changes; the script checks that by comparing the two XMLs element by element.

Usage (from SimVascular_project_files)
  python output/pipeline/retime_sites.py --from healthy_01_5pt/run_apd1 --to healthy_01_5pt/run_apd2 \\
         --start RV_sept=1 RV_mod=11
"""
import argparse
import glob
import hashlib
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET

LINES = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def strip_comments(raw):
    return re.sub(r"<!--.*?-->", "", raw, flags=re.S)


def stim_blocks(raw):
    """Stimulus domains: site name -> (domain id, block text, start time)."""
    out = {}
    for mt in re.finditer(r'[ \t]*<Domain id="(\d+)">.*?</Domain>[ \t]*\n', raw, flags=re.S):
        blk = mt.group(0)
        if "<Stimulus" not in blk:
            continue
        name = re.search(r"<!--\s*([A-Za-z_]+)", blk)
        st = re.findall(r"<Start_time>\s*([-+0-9.eE]+)\s*</Start_time>", blk)
        if name is None or len(st) != 1:
            sys.exit(f"stimulus domain {mt.group(1)}: no site name in its comment or not one <Start_time>")
        out[name.group(1)] = (int(mt.group(1)), blk, float(st[0]))
    return out


def main():
    ap = argparse.ArgumentParser(description="A new run folder that differs from an existing one only in the "
                                             "start times of named stimulus sites.")
    ap.add_argument("--from", dest="src", required=True, help="existing run folder (its solver_*.xml and inputs)")
    ap.add_argument("--to", dest="dst", required=True, help="new run folder")
    ap.add_argument("--start", nargs="+", required=True, metavar="SITE=MS", help="new start times, e.g. RV_mod=11")
    a = ap.parse_args()
    xmls = sorted(glob.glob(os.path.join(a.src, "solver_*.xml")))
    if len(xmls) != 1:
        sys.exit(f"{a.src}: expected one solver_*.xml, found {len(xmls)}")
    if os.path.isdir(a.dst) and os.listdir(a.dst):
        sys.exit(f"{a.dst} exists and is not empty: give a new run folder")
    xml_path = xmls[0]
    raw = open(xml_path, encoding="utf-8").read()
    blocks = stim_blocks(raw)
    want = {}
    for item in a.start:
        if "=" not in item:
            sys.exit(f"--start {item}: use SITE=MS")
        k, v = item.split("=", 1)
        if k not in blocks:
            sys.exit(f"--start {k}: no such site; the XML has {', '.join(blocks)}")
        want[k] = float(v)
    new_t = {k: want.get(k, t) for k, (_, _, t) in blocks.items()}
    lv = [t for k, t in new_t.items() if k.startswith("LV")]
    onset = min(lv) if lv else min(new_t.values())
    say("retime_sites.py")
    say(f"  from {xml_path}")
    say("  site start times (ms): " + ", ".join(f"{k} {blocks[k][2]:g} -> {new_t[k]:g}" if k in want else f"{k} {new_t[k]:g}"
                                              for k in blocks))
    new = raw
    for k, (did, blk, t_old) in blocks.items():
        b2 = blk
        if k in want:
            b2, nrep = re.subn(r"(<Start_time>)\s*[-+0-9.eE]+\s*(</Start_time>)", rf"\g<1> {new_t[k]:.1f} \g<2>", b2)
            assert nrep == 1
        b2, _ = re.subn(r"fires [-+0-9.]+ ms after LV onset", f"fires {new_t[k] - onset:g} ms after LV onset", b2)
        if b2 != blk:
            assert new.count(blk) == 1
            new = new.replace(blk, b2)
    note = ("     Site timing changed by retime_sites.py from " + os.path.normpath(a.src) + ": "
            + ", ".join(f"{k} {blocks[k][2]:g} -> {new_t[k]:g} ms" for k in want) + "; nothing else changed.\n")
    if "--" in note:
        sys.exit("internal error: '--' in the header note")
    m = list(re.finditer(r"\n[ \t]*=+[ \t]*-->", new))
    if not m:
        sys.exit("no header comment ending '===== -->' to add the note to")
    k0 = m[0].start() + 1
    new = new[:k0] + note + new[k0:]
    os.makedirs(a.dst, exist_ok=True)
    out_xml = os.path.join(a.dst, os.path.basename(xml_path))
    with open(out_xml, "w", encoding="utf-8") as fh:
        fh.write(new)

    # files the XML needs
    r_old = ET.fromstring(strip_comments(raw).encode("utf-8"))
    need = set()
    for tag in ("Mesh_file_path", "Fiber_direction_file_path", "Domain_file_path", "Include_xml", "X_coords_file_path",
                "Y_coords_file_path", "Z_coords_file_path"):
        need |= {e.text.strip() for e in r_old.iter(tag) if e.text and e.text.strip()}
    for f in sorted(need):
        sp = os.path.join(a.src, f)
        if not os.path.isfile(sp):
            sys.exit(f"{sp} is named in the XML but missing")
        shutil.copyfile(sp, os.path.join(a.dst, f))

    # checks
    say("\nChecks")
    fails = []

    def check(name, ok, detail):
        say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            fails.append(name)
    r_new = ET.fromstring(strip_comments(open(out_xml, encoding="utf-8").read()).encode("utf-8"))
    norm = lambda r: [(e.tag, (e.text or "").strip(), sorted(e.attrib.items())) for e in r.iter()]
    old_items, new_items = norm(r_old), norm(r_new)
    diff = [(o, n_) for o, n_ in zip(old_items, new_items) if o != n_]
    exp = {(f"{blocks[k][2]:g}", f"{new_t[k]:g}") for k in want if blocks[k][2] != new_t[k]}
    got = {(f"{float(o[1]):g}", f"{float(n_[1]):g}") for o, n_ in diff if o[0] == n_[0] == "Start_time"}
    check("XML: only the named start times changed", len(old_items) == len(new_items) and
          all(o[0] == n_[0] == "Start_time" for o, n_ in diff) and got == exp and len(diff) == sum(
              blocks[k][2] != new_t[k] for k in want), f"{len(diff)} values differ ({', '.join(f'{x} -> {y}' for x, y in sorted(got))})")
    sb = stim_blocks(open(out_xml, encoding="utf-8").read())
    check("start times read back", all(abs(sb[k][2] - new_t[k]) < 1e-9 for k in blocks),
          ", ".join(f"{k} {sb[k][2]:g}" for k in sb))
    same = all(md5(os.path.join(a.src, f)) == md5(os.path.join(a.dst, f)) for f in need)
    check("inputs copied byte for byte", same, f"{len(need)} files: " + ", ".join(sorted(need)))
    if fails:
        say("\nFAILED: " + ", ".join(fails) + " -- do not run this folder")
    with open(os.path.join(a.dst, "retime_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {a.dst}: {os.path.basename(out_xml)}, {len(need)} input files, retime_report.txt")
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()
