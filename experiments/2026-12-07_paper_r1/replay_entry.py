"""R-1 回放入口：先从发行 wheel 的解包目录导入 jaxpbsa（确保后续 `sys.path.insert(仓库根)` 不会换成仓库源码），
再以 __main__ 运行指定脚本。用法：python replay_entry.py <wheel_unpacked> <script.py> [args...]

jaxpbsa 一旦在 sys.modules 中，后续的 `import jaxpbsa.xxx` 都按该包的 __path__（wheel 目录）解析，
与 sys.path 顺序无关。实际加载路径写到 stderr 第一行，供核对。
"""
import importlib
import runpy
import sys

wheel, script, args = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, wheel)
import jaxpbsa  # noqa: E402

for sub in ("engine", "functional", "autodiff", "pb", "apbs", "openmm_io", "formats"):
    importlib.import_module(f"jaxpbsa.{sub}")
if not jaxpbsa.__file__.startswith(wheel):
    raise SystemExit(f"jaxpbsa 没有从 wheel 导入：{jaxpbsa.__file__}")
print(f"[replay] jaxpbsa {jaxpbsa.__version__} from {jaxpbsa.__file__}", file=sys.stderr, flush=True)
sys.argv = [script] + args
runpy.run_path(script, run_name="__main__")
mods = sorted({m.__file__ for n, m in sys.modules.items() if n.startswith("jaxpbsa") and getattr(m, "__file__", None)})
outside = [f for f in mods if not f.startswith(wheel)]
print(f"[replay] jaxpbsa modules loaded: {len(mods)}; outside wheel: {outside}", file=sys.stderr, flush=True)
