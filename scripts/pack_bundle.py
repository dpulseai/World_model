"""
pack_bundle.py (Root wrapper)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Executes amd_mi300x_bundle/pack_bundle.py from the repository root.
"""

from pathlib import Path
import sys

bundle_script = Path(__file__).resolve().parent.parent / "amd_mi300x_bundle" / "pack_bundle.py"
if bundle_script.exists():
    import runpy
    runpy.run_path(str(bundle_script), run_name="__main__")
else:
    print(f"Error: {bundle_script} not found.")
    sys.exit(1)
