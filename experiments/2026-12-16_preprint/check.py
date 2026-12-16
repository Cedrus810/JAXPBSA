"""Local preprint inventory and portable Table 8 replay. Standard library only."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

here = Path(__file__).resolve().parent
exp = here.parent
docs = exp.parent / 'docs'
main, si = [(docs / f'ONLINE_MMPBSA_PAPER{name}_DRAFT.md').read_text() for name in ('', '_SI')]
for label, src in [('Main', main), ('SI', si)]:
    links = re.findall(r'(!?)\[[^\]\n]*\]\(([^)]+)\)', src)
    local = [path for _, path in links if not path.startswith(('http', '#'))]
    for path in local:
        assert (docs / path).is_file(), path
    print(label, 'local links', len(local), 'image references', sum(bool(m) for m, _ in links))
print('Abstract whitespace tokens', len(main.split('## Abstract')[1].split('## 1. Introduction')[0].split()))
for name in ['2026-12-07_paper_r1/jaxpbsa_1.3.0_paper_v0.6_archive.tar.gz',
             '2026-12-09_focus_archive/jaxpbsa_focus_2026-12-09_archive_v2.tar.gz']:
    with tarfile.open(exp / name) as archive:
        data = {m.name.split('/', 1)[1]: hashlib.sha256(archive.extractfile(m).read()).hexdigest()
                for m in archive if m.isfile()}
        manifest = next(m for m in archive if m.name.endswith('/MANIFEST.sha256'))
        lines = archive.extractfile(manifest).read().decode().splitlines()
        for line in lines:
            digest, path = line.split(None, 1)
            assert data[path] == digest, path
        assert len(lines) == len(data) - 1
        print(name, len(lines), 'digests verified')
        for path in data:
            if path.endswith('.whl'):
                print('wheel', data[path])
src = exp / '2026-12-13_inverse_design'
output = here / 'table8_replay.zip'
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    files = ['table8.py', 'out/charge_opt.json', 'out/param_calib.json']
    with ZipFile(root / output.name, 'w', ZIP_DEFLATED) as z:
        for path in files:
            z.write(src / path, path)
        z.writestr('README.txt', 'Run python -I table8.py after extraction. Rebuilds Table 8 from stored outputs. No PB solves or trajectory inputs. Only b1_sensitivity is used from param_calib.json.\n')
    with ZipFile(root / output.name) as z:
        z.extractall(root)
    rows = subprocess.check_output([sys.executable, '-I', 'table8.py'], cwd=root, text=True)
    assert len(rows.splitlines()) == 3 and rows in main.split('**Table 8.')[1].split('## References')[0]
    output.write_bytes((root / output.name).read_bytes())
    print('Table 8 matches all three rows.', output.name, hashlib.sha256(output.read_bytes()).hexdigest())
