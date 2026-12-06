"""python -m jaxpbsa.apbs INPUT [--out DIR] [--fp32]"""
import argparse
import json
import sys

from .run import UnsupportedInput, run_input


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m jaxpbsa.apbs")
    ap.add_argument("input")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args(argv)
    try:
        res = run_input(a.input, a.out, precision=32 if a.fp32 else 64)
    except UnsupportedInput as ex:
        print("未支持的输入选项:\n  " + "\n  ".join(ex.msgs), file=sys.stderr)
        return 2
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if any(r["converged"] is False for r in res):  # mg-dummy 块为 None, 不算未收敛
        print("有 ELEC 块未收敛, 输出照常写出, 不可当作结果使用", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
