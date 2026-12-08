"""Run suite tests, configured-engine synthetic checks, and original v13 tests."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
commands=[([sys.executable,'-m','unittest','discover','-s','tests','-v'],root),
          ([sys.executable,str(root/'study_support'/'engine_smoke.py'),'--root',str(root)],root),
          ([sys.executable,'-m','unittest','discover','-s','tests','-q'],root/'transverse plate analysis')]
failed=False
for command,cwd in commands:
    if subprocess.run(command,cwd=cwd).returncode:failed=True
sys.exit(1 if failed else 0)
