"""APBS 旧格式输入解析 (2.0 附录 §1、§2、§8 批次 1)。

解析覆盖面 > 执行覆盖面: 识别的关键字都保存; unsupported_phase1() 列出本版不能执行或不能声称
等价的选项, 每条带块名与行号。未知关键字是错误 (不静默跳过)。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


class ApbsInputError(ValueError):
    pass


@dataclass
class ReadItem:
    kind: str          # mol / parm / diel / charge / kappa / pot / mesh
    fmt: str
    paths: list
    line: int


@dataclass
class WriteItem:
    kind: str
    fmt: str
    stem: str
    line: int


@dataclass
class PrintBlock:
    kind: str                  # energy / elecEnergy (elecForce is recognized only)
    terms: list                # [(+1/-1, 1-based ELEC number or name), ...]
    line: int


@dataclass
class ElecBlock:
    name: str | None
    line: int
    method: str | None = None
    dime: tuple | None = None
    grid: tuple | None = None
    glen: tuple | None = None
    gcent: tuple | None = None       # ("mol", id) | ("xyz", x, y, z)
    cglen: tuple | None = None
    fglen: tuple | None = None
    cgcent: tuple | None = None
    fgcent: tuple | None = None
    mol: int | None = None
    equation: str | None = None
    bcfl: str | None = None
    pdie: float | None = None
    sdie: float | None = None
    chgm: str | None = None
    srfm: str | None = None
    srad: float | None = None
    swin: float | None = None
    sdens: float | None = None
    temp: float | None = None
    ions: list = field(default_factory=list)       # (charge, conc_M, radius_A)
    calcenergy: str = "no"
    calcforce: str = "no"
    writes: list = field(default_factory=list)
    usemap: dict = field(default_factory=dict)     # kind -> map id (1-based)
    etol: float | None = None
    nlev: int | None = None
    other: list = field(default_factory=list)      # (keyword, line): 识别但第一批未建模

    @property
    def where(self) -> str:
        return f"elec {self.name or '(未命名)'} (第 {self.line} 行)"


@dataclass
class ApolarBlock:
    """APOLAR 块 (快照 generic/apolparm.c; 计划 2026-12-04-jaxpbsa-2-0-apolar.md)。"""
    name: str | None
    line: int
    mol: int | None = None
    grid: tuple | None = None
    bconc: float | None = None
    dpos: float | None = None
    gamma: float | None = None
    press: float | None = None
    sdens: float | None = None
    srad: float | None = None
    srfm: str | None = None
    swin: float | None = None
    temp: float | None = None
    calcenergy: str = "no"
    calcforce: str = "no"

    @property
    def where(self) -> str:
        return f"apolar {self.name or '(未命名)'} (第 {self.line} 行)"


#: APOLparm_check (apolparm.c:179-236) 要求全部显式给出
APOLAR_REQUIRED = ("grid", "mol", "bconc", "sdens", "dpos", "press", "srfm", "srad", "swin",
                   "temp", "gamma")


@dataclass
class ApbsInput:
    reads: list
    elecs: list
    prints: list
    base_dir: str
    apolars: list = field(default_factory=list)

    def path(self, p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(self.base_dir, p)


_METHODS = {"mg-manual", "mg-auto", "mg-para", "mg-dummy", "fe-manual", "tabi", "bem",
            "bem-manual", "pygbe", "geoflow", "geoflow-auto", "pbam", "pbam-auto", "pbsam",
            "pbsam-auto"}
_EQUATIONS = {"lpbe", "npbe", "lrpbe", "nrpbe", "smpbe"}
#: 第一批不建模、只记录的 ELEC 关键字及其参数个数
_OTHER_ARITY = {"pdime": 3, "ofrac": 1, "async": 1, "useaqua": 0,
                "gamma": 1, "zmem": 1, "Lmem": 1, "lmem": 1, "mdie": 1, "memv": 1,
                "usemesh": 1, "domainLength": 3, "akeyPRE": 1, "akeySOLVE": 1, "ekey": 1,
                "targetNum": 1, "targetRes": 1, "maxsolve": 1, "maxvert": 1}


class _Toks:
    def __init__(self, text):
        self.t = []
        for ln, line in enumerate(text.splitlines(), 1):
            for w in line.split("#", 1)[0].split():
                self.t.append((w, ln))
        self.i = 0

    def more(self):
        return self.i < len(self.t)

    def peek(self):
        return self.t[self.i][0].lower() if self.more() else None

    def next(self, what="参数"):
        if not self.more():
            ln = self.t[-1][1] if self.t else 0
            raise ApbsInputError(f"第 {ln} 行之后: 输入提前结束, 缺{what}")
        w, ln = self.t[self.i]
        self.i += 1
        return w, ln

    def floats(self, n, what):
        out = []
        for _ in range(n):
            w, ln = self.next(what)
            try:
                out.append(float(w))
            except ValueError:
                raise ApbsInputError(f"第 {ln} 行: {what} 需要数字, 得到 {w!r}") from None
        return tuple(out)


def _parse_read(tk, reads):
    while True:
        w, ln = tk.next("READ 内容或 end")
        k = w.lower()
        if k == "end":
            return
        if k in ("mol", "parm", "charge", "kappa", "pot", "mesh"):
            fmt = tk.next("格式")[0].lower()
            reads.append(ReadItem(k, fmt, [tk.next("路径")[0]], ln))
        elif k == "diel":
            fmt = tk.next("格式")[0].lower()
            reads.append(ReadItem(k, fmt, [tk.next("路径")[0] for _ in range(3)], ln))
        else:
            raise ApbsInputError(f"第 {ln} 行: READ 块里未知关键字 {w!r}")


def _parse_elec(tk, start_line, elecs):
    e = ElecBlock(name=None, line=start_line)
    if tk.peek() == "name":
        tk.next()
        e.name = tk.next("块名")[0]
    while True:
        w, ln = tk.next("ELEC 内容或 end")
        k = w.lower()
        if k == "end":
            elecs.append(e)
            return
        if k in _METHODS:
            e.method = k
        elif k in _EQUATIONS:
            e.equation = k
        elif k == "dime":
            e.dime = tuple(int(v) for v in tk.floats(3, "dime"))
        elif k == "grid":
            e.grid = tk.floats(3, "grid")
        elif k == "glen":
            e.glen = tk.floats(3, "glen")
        elif k in ("gcent", "cgcent", "fgcent"):
            if tk.peek() == "mol":
                tk.next()
                val = ("mol", int(tk.floats(1, k)[0]))
            else:
                val = ("xyz",) + tk.floats(3, k)
            setattr(e, k, val)
        elif k in ("cglen", "fglen"):
            setattr(e, k, tk.floats(3, k))
        elif k == "mol":
            e.mol = int(tk.floats(1, "mol")[0])
        elif k in ("bcfl", "chgm", "srfm", "calcenergy", "calcforce"):
            setattr(e, k, tk.next(k)[0].lower())
        elif k in ("pdie", "sdie", "srad", "swin", "sdens", "temp", "etol"):
            setattr(e, k, tk.floats(1, k)[0])
        elif k == "nlev":
            e.nlev = int(tk.floats(1, "nlev")[0])
        elif k == "ion":
            if tk.peek() == "charge":
                vals = {}
                for _ in range(3):
                    key = tk.next("ion 关键字")[0].lower()
                    vals[key] = tk.floats(1, f"ion {key}")[0]
                e.ions.append((vals["charge"], vals["conc"], vals["radius"]))
            else:
                e.ions.append(tk.floats(3, "ion"))
        elif k == "write":
            kind = tk.next("write 类型")[0].lower()
            fmt = tk.next("write 格式")[0].lower()
            e.writes.append(WriteItem(kind, fmt, tk.next("write 文件名")[0], ln))
        elif k == "writemat":
            tk.next(); tk.next()
            e.other.append((k, ln))
        elif k == "usemap":
            kind = tk.next("usemap 类型")[0].lower()
            e.usemap[kind] = int(tk.floats(1, "usemap id")[0])
        elif w in _OTHER_ARITY or k in _OTHER_ARITY:
            for _ in range(_OTHER_ARITY.get(w, _OTHER_ARITY.get(k))):
                tk.next(w)
            e.other.append((w, ln))
        else:
            raise ApbsInputError(f"第 {ln} 行: {e.where} 里未知关键字 {w!r}")


def parse_apbs_input(text: str, base_dir: str = ".") -> ApbsInput:
    tk = _Toks(text)
    reads, elecs, prints, apolars = [], [], [], []
    while tk.more():
        w, ln = tk.next()
        k = w.lower()
        if k == "read":
            _parse_read(tk, reads)
        elif k == "elec":
            _parse_elec(tk, ln, elecs)
        elif k == "print":
            items = []
            while (x := tk.next("PRINT 内容或 end")[0]).lower() != "end":
                items.append(x)
            prints.append((items, ln))
        elif k == "apolar":
            _parse_apolar(tk, ln, apolars)
        elif k == "quit":
            break
        else:
            raise ApbsInputError(f"第 {ln} 行: 未知顶层关键字 {w!r}")
    resolved = []
    for items, ln in prints:
        if not items:
            raise ApbsInputError(f"第 {ln} 行: PRINT 缺关键字")
        kind = items[0].lower()
        if kind not in ("energy", "elecenergy", "elecforce", "force", "apolenergy", "apolforce"):
            raise ApbsInputError(f"第 {ln} 行: PRINT 未知关键字 {items[0]!r}")
        rest = items[1:]
        if not rest or len(rest) % 2 == 0:
            raise ApbsInputError(f"第 {ln} 行: PRINT 需要 CALC [(+|-) CALC ...] end")
        terms = []
        for i, ref in enumerate(rest):
            if i % 2:
                if ref not in ("+", "-"):
                    raise ApbsInputError(f"第 {ln} 行: PRINT 需要 + 或 -, 得到 {ref!r}")
                continue
            sign = 1 if i == 0 or rest[i - 1] == "+" else -1
            # apolEnergy/apolForce 引用 APOLAR 块, 其余引用 ELEC 块 (nosh.c printcalc)
            pool, what = ((apolars, "APOLAR") if kind in ("apolenergy", "apolforce")
                          else (elecs, "ELEC"))
            if ref.isdigit():
                idx = int(ref) - 1
                if idx < 0 or idx >= len(pool):
                    raise ApbsInputError(f"第 {ln} 行: PRINT 编号 {ref} 超出 {what} 范围")
            else:
                matches = [i for i, e in enumerate(pool) if e.name and e.name.lower() == ref.lower()]
                if not matches:
                    raise ApbsInputError(f"第 {ln} 行: PRINT 找不到名为 {ref!r} 的 {what}")
                idx = matches[0]
            terms.append((sign, idx))
        resolved.append(PrintBlock(kind, terms, ln))
    return ApbsInput(reads, elecs, resolved, base_dir, apolars)


def _parse_apolar(tk, ln, apolars):
    """nosh.c:1324-1370 NOsh_parseAPOLAR + apolparm.c APOLparm_parseToken。块必须以 name 开头。"""
    if tk.peek() != "name":
        raise ApbsInputError(f"第 {ln} 行: APOLAR 块必须以 name 开头 (nosh.c NOsh_parseAPOLAR)")
    tk.next()
    a = ApolarBlock(name=tk.next("块名")[0], line=ln)
    while True:
        w, wl = tk.next("APOLAR 内容或 end")
        k = w.lower()
        if k == "end":
            apolars.append(a)
            return
        if k == "grid":
            a.grid = tk.floats(3, "grid")
        elif k == "mol":
            a.mol = int(tk.floats(1, "mol")[0])
        elif k in ("bconc", "dpos", "gamma", "press", "sdens", "srad", "swin", "temp"):
            setattr(a, k, tk.floats(1, k)[0])
        elif k == "srfm":
            v = tk.next("srfm")[0].lower()
            if v != "sacc":  # apolparm.c:287-307 只接受 sacc
                raise ApbsInputError(f"第 {wl} 行: {a.where} 的 srfm 只能是 sacc, 得到 {v!r}")
            a.srfm = v
        elif k in ("calcenergy", "calcforce"):
            v = tk.next(k)[0].lower()
            if v not in ("no", "total", "comps"):
                raise ApbsInputError(f"第 {wl} 行: {a.where} 的 {k} 只能是 no/total/comps")
            setattr(a, k, v)
        elif k in ("dime", "glen"):
            raise ApbsInputError(f"第 {wl} 行: APOLAR 的 {k} 已被 grid 取代 (apolparm.c:592-600)")
        else:
            raise ApbsInputError(f"第 {wl} 行: {a.where} 里未知关键字 {w!r}")


def elec_spacing(e: ElecBlock) -> tuple:
    if e.grid is not None:
        return e.grid
    if e.glen is not None and e.dime is not None:
        return tuple(L / (n - 1) for L, n in zip(e.glen, e.dime))
    return (float("nan"),) * 3


def ionic_strength(e: ElecBlock) -> float:
    """I = ½Σ cᵢqᵢ² (M), vpbe.c:399。"""
    return 0.5 * sum(ci * qi * qi for qi, ci, _ in e.ions)


def max_ion_radius(e: ElecBlock) -> float:
    """vpbe.c:397: 全部已声明离子的最大半径 (与浓度无关)。"""
    return max([r for _, _, r in e.ions], default=0.0)


_PH1_WRITES = {"pot", "charge", "dielx", "diely", "dielz", "kappa"}
#: Phase 4.4 派生场与可及度图 (计划 2026-12-04-jaxpbsa-2-0-derived-fields.md), 只在 mg-manual/mg-dummy
_DERIVED_WRITES = {"lap", "edens", "ndens", "qdens", "smol", "sspl", "vdw", "ivdw"}
_NEEDS_POT = {"lap", "edens", "ndens", "qdens"}


def unsupported_phase1(inp: ApbsInput) -> list:
    msgs = []
    for r in inp.reads:
        if r.kind == "mol" and r.fmt != "pqr":
            msgs.append(f"READ 第 {r.line} 行: mol {r.fmt} 未支持 (第一批只读 pqr)")
        elif r.kind in ("diel", "charge") and r.fmt != "dx":
            msgs.append(f"READ 第 {r.line} 行: {r.kind} {r.fmt} 未支持 (第一批只读 ASCII dx)")
        elif r.kind == "pot" and r.fmt != "dx":
            msgs.append(f"READ 第 {r.line} 行: pot {r.fmt} 未支持 (只读 ASCII dx)")
        elif r.kind == "parm" and r.fmt == "flat":  # Phase 4.4 APOLAR E2: vparam.c flat
            if sum(1 for x in inp.reads if x.kind == "parm") > 1:
                msgs.append(f"READ 第 {r.line} 行: 只支持一个参数文件")
        elif r.kind in ("parm", "mesh", "kappa"):
            msgs.append(f"READ 第 {r.line} 行: {r.kind} 属后续批次")
    for e in inp.elecs:
        w = e.where
        if e.method not in ("mg-manual", "mg-dummy", "mg-auto"):
            msgs.append(f"{w}: 方法 {e.method} 未支持 (现支持 mg-manual、mg-dummy、mg-auto)")
        if e.method == "mg-auto":
            for need in ("dime", "cglen", "fglen", "cgcent", "fgcent"):
                if getattr(e, need) is None:
                    msgs.append(f"{w}: mg-auto 缺 {need}")
            if e.usemap:
                msgs.append(f"{w}: mg-auto 暂不支持 usemap")
        if e.method == "mg-dummy":
            # mg-dummy 只构图不求解 (附录 §2), 没有电势可写
            for wr in e.writes:
                if wr.kind == "pot":
                    msgs.append(f"{w} write 第 {wr.line} 行: mg-dummy 不求解, 不能 write pot")
        if e.equation not in ("lpbe", "npbe"):
            msgs.append(f"{w}: 方程 {e.equation} 未支持 (现支持 lpbe、npbe)")
        if e.equation == "npbe":  # Phase 4.4 (计划 2026-12-04-jaxpbsa-2-0-npbe.md)
            if e.method != "mg-manual":
                msgs.append(f"{w}: npbe 目前只支持 mg-manual ({e.method} 的分区 qm 能量未实现)")
            if e.calcforce != "no":
                msgs.append(f"{w}: npbe + calcforce 未支持 (ib 力的非线性分支未实现)")
            if e.calcenergy == "comps":
                msgs.append(f"{w}: npbe + calcenergy comps 未支持 (逐原子/分量输出按线性公式, "
                            "npbe 的 qf/diel/qm 见结果的 npbe 字段)")
        if e.bcfl not in ("zero", "sdh", "mdh", "focus", "map"):
            msgs.append(f"{w}: bcfl {e.bcfl} 未支持 (现支持 zero、sdh、mdh、focus、map)")
        if e.bcfl == "focus":
            msgs.append(f"{w}: bcfl focus 由 mg-auto 内部生成; 第一层请用 zero/sdh/mdh")
        if e.bcfl == "map" and "pot" not in e.usemap:
            msgs.append(f"{w}: bcfl map 需要 usemap pot")
        if e.chgm not in ("spl0", "spl2", "spl4"):
            msgs.append(f"{w}: chgm {e.chgm} 未支持 (现支持 spl0、spl2、spl4)")
        if e.method == "mg-auto" and e.chgm == "spl2":
            msgs.append(f"{w}: mg-auto + spl2 的分区体积能量尚未实现")
        if "diel" not in e.usemap and e.srfm not in ("mol", "smol", "spl2", "spl4"):
            msgs.append(f"{w}: srfm {e.srfm} 未支持 (现支持 mol、smol、spl2、spl4)")
        if e.srfm in ("spl2", "spl4") and e.swin is None:  # pbeparm.c:237-248 PBEparm_check
            msgs.append(f"{w}: srfm {e.srfm} 必须给 swin (APBS: SWIN not set)")
        net = sum(qi * ci for qi, ci, _ in e.ions)
        if abs(net) > 1e-12:  # vpbe.c:405-409 同样拒绝
            msgs.append(f"{w}: ion 净电荷 Σcq = {net:g} M ≠ 0, 不满足电中性")
        if e.temp is not None and e.temp != 298.15:
            msgs.append(f"{w}: temp {e.temp} 未支持 (第一批固定 298.15 K)")
        if e.calcforce not in ("no", "total", "comps"):
            msgs.append(f"{w}: calcforce {e.calcforce} 未支持 (现支持 no/total/comps)")
        elif e.calcforce != "no":  # Phase 4.4 (计划 2026-12-03-jaxpbsa-2-0-calcforce.md)
            if e.method != "mg-manual":
                msgs.append(f"{w}: calcforce 目前只支持 mg-manual ({e.method} 的分区力未实现)")
            if e.chgm not in ("spl2", "spl4"):
                msgs.append(f"{w}: calcforce + chgm {e.chgm} 未支持 (qf 力只实现 spl2/spl4)")
            if "charge" in e.usemap:
                msgs.append(f"{w}: calcforce + usemap charge 未支持")
        if e.calcenergy not in ("no", "total", "comps"):
            msgs.append(f"{w}: calcenergy {e.calcenergy} 未支持 (现支持 no/total/comps)")
        if e.calcenergy == "comps" and e.method == "mg-auto":
            msgs.append(f"{w}: mg-auto + calcenergy comps 的分区场能量尚未实现")
        hs = elec_spacing(e)
        if e.method != "mg-auto" and not (hs[0] == hs[1] == hs[2]):
            msgs.append(f"{w}: 三轴间距 {hs} 不相等, 第一批只支持等间距")
        if e.method == "mg-auto" and e.dime is not None:
            # focus_levels 只做等间距; 在这里列出, 不让它在运行时抛 ValueError
            for name, glen in (("cglen", e.cglen), ("fglen", e.fglen)):
                if glen is not None:
                    gh = tuple(L / (n - 1) for L, n in zip(glen, e.dime))
                    if not (gh[0] == gh[1] == gh[2]):
                        msgs.append(f"{w}: {name} 的三轴间距 {gh} 不相等, mg-auto 只支持等间距")
        needs = ("dime", "mol", "pdie", "sdie") if e.method == "mg-auto" else ("dime", "gcent", "mol", "pdie", "sdie")
        for need in needs:
            if getattr(e, need) is None:
                msgs.append(f"{w}: 缺 {need}")
        if e.method != "mg-auto" and e.grid is None and e.glen is None:
            msgs.append(f"{w}: 缺 grid 或 glen")
        for wr in e.writes:
            if wr.kind == "atompot":
                if wr.fmt != "flat":
                    msgs.append(f"{w} write 第 {wr.line} 行: atompot 只支持 flat")
                if e.method == "mg-dummy":
                    msgs.append(f"{w} write 第 {wr.line} 行: mg-dummy 不求解, 不能 write atompot")
            elif wr.kind in _DERIVED_WRITES and wr.fmt == "dx":
                if e.method == "mg-auto":
                    msgs.append(f"{w} write 第 {wr.line} 行: mg-auto 下 {wr.kind} 未支持")
                elif e.method == "mg-dummy" and wr.kind in _NEEDS_POT:
                    msgs.append(f"{w} write 第 {wr.line} 行: mg-dummy 不求解, 不能 write {wr.kind}")
                elif wr.kind == "sspl" and e.swin is None:
                    msgs.append(f"{w} write 第 {wr.line} 行: write sspl 需要 swin")
            elif wr.kind not in _PH1_WRITES or wr.fmt != "dx":
                msgs.append(f"{w} write 第 {wr.line} 行: {wr.kind} {wr.fmt} 未支持")
        for kind in e.usemap:
            if kind not in ("diel", "charge", "pot"):
                msgs.append(f"{w}: usemap {kind} 未支持 (现支持 diel/charge/pot)")
        for kw, ln in e.other:
            msgs.append(f"{w} 第 {ln} 行: {kw} 已识别, 第一批未实现")
    for a in inp.apolars:
        w = a.where
        for need in APOLAR_REQUIRED:
            if getattr(a, need) is None:
                msgs.append(f"{w}: 缺 {need} (APOLparm_check 要求全部显式给出)")
        if a.bconc not in (None, 0.0) and not any(r.kind == "parm" for r in inp.reads):
            msgs.append(f"{w}: bconc ≠ 0 需要 read parm 提供 WAT OW 与原子 ε (routines.c initAPOL)")
    for p in inp.prints:
        if p.kind in ("apolenergy",):
            for _, idx in p.terms:
                if inp.apolars[idx].calcenergy != "total":
                    msgs.append(f"PRINT 第 {p.line} 行: APOLAR {idx + 1} 未设置 calcenergy total")
            continue
        if p.kind == "apolforce":  # printApolForce (routines.c:3948)
            cf = {inp.apolars[idx].calcforce for _, idx in p.terms}
            if "no" in cf:
                msgs.append(f"PRINT 第 {p.line} 行: 引用的 APOLAR 未设置 calcforce")
            elif len(cf) > 1:
                msgs.append(f"PRINT 第 {p.line} 行: 各 APOLAR 的 calcforce 不一致")
            continue
        if p.kind not in ("energy", "elecenergy", "force", "elecforce"):
            msgs.append(f"PRINT 第 {p.line} 行: {p.kind} 未支持 (现支持静电能量与力的加减)")
        force = p.kind in ("force", "elecforce")
        for _, idx in p.terms:
            if force and inp.elecs[idx].calcforce == "no":
                msgs.append(f"PRINT 第 {p.line} 行: ELEC {idx + 1} 未设置 calcforce")
            if not force and inp.elecs[idx].calcenergy == "no":
                msgs.append(f"PRINT 第 {p.line} 行: ELEC {idx + 1} 未设置 calcenergy")
        if force and len({inp.elecs[i].calcforce for _, i in p.terms}) > 1:
            # routines.c printElecForce: "Inconsistent calcforce declarations"
            msgs.append(f"PRINT 第 {p.line} 行: 各 ELEC 的 calcforce 不一致")
    return msgs
