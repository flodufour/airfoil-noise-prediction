"""Build the Moodle archive Group_<N>_DS_Project.zip from tracked files.

Usage (repo root): python scripts/build_zip.py <group-number>
Refuses to build if a mandatory file is missing. Course PDFs and generated results are excluded.
"""
from pathlib import Path
import subprocess
import sys
import zipfile

root = Path(__file__).resolve().parents[1]
group = sys.argv[1] if len(sys.argv) > 1 else "XX"
name = f"Group_{group}_DS_Project"
report_pdf = f"report/Report_Group_{group}.pdf"

mandatory = ["requirements.txt", "notebooks", report_pdf, "ai_governance/CONTRIBUTIONS.md",
             "ai_governance/PROMPT_LOG.md", "ai_governance/AI_AUDIT.md"]
missing = [m for m in mandatory if not (root / m).exists()]
if missing:
    sys.exit(f"Missing mandatory items: {missing}")

tracked = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True).stdout.split()
keep_dirs = ("notebooks/", "src/", "scripts/", "tests/", "data/", "ai_governance/", "report/")
keep_files = {"requirements.txt", "requirements-dev.txt", "README.md", "LICENSE"}
files = sorted({f for f in tracked if f.startswith(keep_dirs) or f in keep_files} | {report_pdf})

out = root / f"{name}.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(root / f, f)
print(f"{out.name}: {len(files)} files")
for f in files:
    print(" ", f)
