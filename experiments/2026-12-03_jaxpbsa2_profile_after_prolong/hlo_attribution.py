#!/usr/bin/env python
"""Attribute scheduled HLO fusions to source lines via stack_frame_id."""
import collections
import json
import os
import re

HLO = os.path.join(os.path.dirname(__file__), "hlo", "s4_complex_h0.5_mg_solvent_pde_mg_pcg.hlo.txt")


def main():
    lines = open(HLO).read().splitlines()
    section = None
    files, funcs, locs, frames = {}, {}, {}, {}
    for line in lines:
        if line in ("FileNames", "FunctionNames", "FileLocations", "StackFrames"):
            section = line
            continue
        if section == "FileNames":
            m = re.match(r'(\d+) "(.*)"', line)
            if m:
                files[int(m.group(1))] = m.group(2)
        elif section == "FunctionNames":
            m = re.match(r'(\d+) "(.*)"', line)
            if m:
                funcs[int(m.group(1))] = m.group(2)
        elif section == "FileLocations":
            m = re.match(r"(\d+) \{file_name_id=(\d+) function_name_id=(\d+) line=(\d+)", line)
            if m:
                locs[int(m.group(1))] = (files[int(m.group(2))], funcs[int(m.group(3))], int(m.group(4)))
        elif section == "StackFrames":
            m = re.match(r"(\d+) \{file_location_id=(\d+)", line)
            if m:
                frames[int(m.group(1))] = locs[int(m.group(2))]
        else:
            section = None
    counts = collections.Counter()
    for line in lines:
        if " fusion(" not in line:
            continue
        m = re.search(r"stack_frame_id=(\d+)", line)
        if m and int(m.group(1)) in frames:
            path, func, line_no = frames[int(m.group(1))]
            counts[(os.path.basename(path), func, line_no)] += 1
    rows = [{"file": k[0], "function": k[1], "line": k[2], "fusions": v}
            for k, v in counts.most_common()]
    out = {"hlo": os.path.relpath(HLO, os.path.dirname(__file__)), "total": sum(counts.values()),
           "attribution": rows}
    with open(os.path.join(os.path.dirname(__file__), "hlo_attribution.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
