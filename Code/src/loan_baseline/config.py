from pathlib import Path


CODE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = CODE_DIR / "data"
OUTPUT_DIR = CODE_DIR / "output"
REPORT_DIR = OUTPUT_DIR / "reports"
TABLE_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = OUTPUT_DIR / "models"
FIGURE_DIR = OUTPUT_DIR / "figures"


for path in [REPORT_DIR, TABLE_DIR, MODEL_DIR, FIGURE_DIR]:
    path.mkdir(parents=True, exist_ok=True)
