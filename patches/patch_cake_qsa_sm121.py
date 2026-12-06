"""Enable FlashInfer's Cake QSA NVFP4 decode on GB10 (DGX Spark, SM 12.1).

The upstream package is "capability-exact" and only maps 12.0 -> sm_120a; the
prebuilt sm_120a cubins do not load on 12.1.  SM 12.1 has the same mma.sync
ISA as 12.0, so we reuse the sm_120a records/tuning tables, recompile their
libraries with -gencode for sm_121a, and install them as the AOT libraries.
Runs at image build time (no GPU needed, only nvcc).
"""
import json
import re
import shutil
import sys
from pathlib import Path

import flashinfer.experimental.cake_qsa_nvfp4 as pkg

P = Path(pkg.__file__).parent
SM121_FLAGS = ["-gencode=arch=compute_121a,code=sm_121a"]

# 1) capability table: 12.1 -> the sm_120a record family
jit = P / "cake_jit.py"
src = jit.read_text()
if "(12, 1):" not in src:
    src, n = re.subn(r'(\(12, 0\): "sm_120a",\n)', r'\1    (12, 1): "sm_120a",\n', src)
    assert n == 1, "ARCH_BY_CAPABILITY anchor not found"
    jit.write_text(src)

# 2) build flags of the sm_120a family -> sm_121a
bj = P / "build.json"
doc = json.loads(bj.read_text())
doc["arch_flags"]["sm_120a"] = SM121_FLAGS
for e in doc["libraries"]:
    if e["arch"] == "sm_120a":
        e["gencode"] = SM121_FLAGS[0]
bj.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")

# 3) drop the sm_120a prebuilt libraries and compile sm_121a replacements
from flashinfer.experimental.cake_qsa_nvfp4 import cake_build  # noqa: E402

names = [e["name"] for e in doc["libraries"] if e["arch"] == "sm_120a"]
for name in names:
    cake_build.prebuilt_path(name).unlink(missing_ok=True)
for name in names:
    spec = cake_build.jit_spec(name)
    spec.build(verbose=False)
    out = Path(spec.get_library_path())
    dst = cake_build.prebuilt_path(name)
    shutil.copy2(out, dst)
    print(f"built {dst.name} ({dst.stat().st_size} bytes)", flush=True)
print(f"cake_qsa_nvfp4: {len(names)} sm_121a libraries installed", file=sys.stderr)
