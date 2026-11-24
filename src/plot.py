"""README figure: predicted vs true bone age on the test split, by sex.

python src/plot.py runs/full
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

p = pd.read_csv(Path(sys.argv[1]) / "predictions.csv")
p = p[p.split == "test"]
fig, ax = plt.subplots(figsize=(6, 6))
for male, color, name in ((1.0, "tab:blue", "boys"), (0.0, "tab:red", "girls")):
    s = p[p.male == male]
    mae = (s.pred_months - s.boneage).abs().mean()
    ax.scatter(s.boneage, s.pred_months, s=6, alpha=0.4, color=color, label=f"{name} (MAE {mae:.1f} mo, n={len(s)})")
ax.plot([0, 230], [0, 230], "k--", lw=1)
ax.set_xlabel("bone age, radiologists (months)"); ax.set_ylabel("predicted (months)")
ax.set_title(f"Test set: MAE {(p.pred_months - p.boneage).abs().mean():.2f} months")
ax.legend(loc="upper left"); fig.tight_layout()
out = Path(__file__).resolve().parent.parent / "docs" / "img" / "pred_vs_true.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=100)
print(out)
