import json
from pathlib import Path
from marine.lower_train import train_lower
b=Path.cwd()
train_lower(json.loads((b/'configs/research.json').read_text())['lower'],b/'results/research')
