"""Run the whole pipeline in order."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
for script in ("data_preprocessing", "sql_analysis", "eda", "train_models",
               "hyperparameter_tuning", "customer_segmentation"):
    print(f"\n##### {script} #####", flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / f"{script}.py")], check=True)
