"""Forward to the independent foundation CLI; prior prototype is archived."""
from pathlib import Path
import subprocess
import sys
root=Path(__file__).resolve().parent/'usv_marine_monitoring_base'
if __name__=='__main__':
    raise SystemExit(subprocess.call([sys.executable,'-X','utf8',str(root/'foundation.py'),*sys.argv[1:]],cwd=root))
