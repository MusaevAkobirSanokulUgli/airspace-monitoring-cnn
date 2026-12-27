"""Re-evaluate the frozen model on saved heldout renders without retraining."""

from pathlib import Path
import torch, numpy as np, json
from perception import Classifier

ROOT = Path(__file__).resolve().parents[2]
torch.set_num_threads(4)
data = np.load(ROOT / "data/rendered_crops.npz")
mask = data["split"] == "heldout"
x = torch.tensor(data["images"][mask])[:, None]
y = data["labels"][mask]
net = Classifier()
net.load_state_dict(
    torch.load(ROOT / "models/silhouette_cnn.pt", map_location="cpu", weights_only=True)
)
net.eval()
with torch.no_grad():
    prediction = net(x).argmax(1).numpy()
confusion = np.zeros((3, 3), int)
for actual, pred in zip(y, prediction):
    confusion[actual, pred] += 1
meta = json.loads((ROOT / "results/dataset_metrics.json").read_text())
misses = sum(r["split"] == "heldout" for r in meta["render_detection_misses"])
correct = int((prediction == y).sum())
result = {
    "frozen_model": True,
    "correct": correct,
    "detected_crops": len(y),
    "detector_misses": misses,
    "conditional_accuracy": correct / len(y),
    "end_to_end_accuracy": correct / (len(y) + misses),
    "confusion": confusion.tolist(),
    "heldout_seed": meta["seed"],
}
(ROOT / "results/cnn_recheck.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
