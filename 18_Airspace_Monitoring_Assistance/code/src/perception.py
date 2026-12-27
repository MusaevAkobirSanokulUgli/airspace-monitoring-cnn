"""Pure CPU perception and mission-gate components; no simulator lifecycle."""

import torch, numpy as np, cv2


class Classifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(1, 12, 5, padding=2),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(12, 24, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Flatten(),
            torch.nn.Linear(24 * 12 * 12, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 3),
        )

    def forward(self, x):
        return self.net(x)


def detect(rgb, background):
    difference = cv2.absdiff(rgb, background).max(axis=2)
    mask = (difference > 35).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    k = 1 + np.argmax(stats[1:, 4])
    x, y, w, h, count = stats[k]
    if count < 12 or w > 500 or h > 350:
        return None
    pad = 4
    x = max(0, x - pad)
    y = max(0, y - pad)
    w = min(rgb.shape[1] - x, w + 2 * pad)
    h = min(rgb.shape[0] - y, h + 2 * pad)
    # Silhouette normalization preserves aspect ratio, avoiding color-label shortcuts.
    crop = mask[y : y + h, x : x + w]
    side = max(w, h)
    square = np.zeros((side, side), np.uint8)
    square[
        (side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w
    ] = crop
    return (
        (int(x), int(y), int(w), int(h)),
        cv2.resize(
            square.astype("float32"), (48, 48), interpolation=cv2.INTER_AREA
        ).astype("float32"),
        centers[k],
    )


def assistance(approved, consent, speed_m_s, detected):
    if not detected:
        return False, "no_confirmed_visual_track"
    if not approved:
        return False, "await_operator_approval"
    if not consent:
        return False, "no_cooperative_assistance_consent"
    if speed_m_s > 2:
        return False, "outside_demonstration_envelope"
    return True, "eligible_for_coordinated_rendezvous"
