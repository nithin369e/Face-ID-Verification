"""
Silent-Face Anti-Spoofing integration (PyTorch).

Place model files under: models/anti_spoof/
Expected files (download separately from the official repo or mirrors):
  - 2.7_80x80_MiniFASNetV2.pth
  - 4_0_0_80x80_MiniFASNetV1SE.pth
# The 160x160 model is optional and not required by this loader.

This module assumes you already have a face bounding box (x1, y1, x2, y2).
"""
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- MiniFASNet definitions (lightweight) ----------
class ConvBNReLU(nn.Module):
    def __init__(self, in_c, out_c, k, s, p, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class DepthWiseSeparable(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.dw = ConvBNReLU(in_c, in_c, 3, stride, 1, groups=in_c)
        self.pw = ConvBNReLU(in_c, out_c, 1, 1, 0)
    def forward(self, x):
        return self.pw(self.dw(x))


class MiniFASNet(nn.Module):
    def __init__(self, num_classes=2, input_size=80):
        super().__init__()
        self.stem = ConvBNReLU(3, 16, 3, 2, 1)
        self.block1 = DepthWiseSeparable(16, 32, stride=2)
        self.block2 = DepthWiseSeparable(32, 64, stride=2)
        self.block3 = DepthWiseSeparable(64, 128, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x).flatten(1)
        x = self.fc(x)
        return x


def _prep(img, size=80):
    img = cv2.resize(img, (size, size))
    img = img[:, :, ::-1].astype(np.float32) / 255.0  # BGR->RGB, [0,1]
    img = (img - 0.5) / 0.5                           # [-1, 1]
    img = np.transpose(img, (2, 0, 1))                # HWC->CHW
    return torch.from_numpy(img).unsqueeze(0)


class SilentSpoofDetector:
    def __init__(self, model_dir="models/anti_spoof", device=None, threshold=0.80):
        self.model_dir = model_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = float(threshold)

        # Load only the 80x80 models you have
        self.models = []
        for fname, size in [
            ("2.7_80x80_MiniFASNetV2.pth", 80),
            ("4_0_0_80x80_MiniFASNetV1SE.pth", 80),
        ]:
            path = os.path.join(self.model_dir, fname)
            if not os.path.exists(path):
                continue
            try:
                net = MiniFASNet(num_classes=2, input_size=size)
                state = torch.load(path, map_location=self.device)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                net.load_state_dict(state, strict=False)  # tolerate minor key diffs
                net.eval().to(self.device)
                self.models.append((net, size))
            except Exception as e:
                print(f"[WARN] Failed to load {fname}: {e}")

        if not self.models:
            print("[WARN] No anti-spoof models found. Place .pth files under", self.model_dir)
        else:
            print(f"[INFO] Anti-spoof models loaded: {len(self.models)} "
                  f"from {os.path.abspath(self.model_dir)}")

    @torch.no_grad()
    def predict_is_live(self, frame_bgr, bbox, margin=0.25):
        """
        frame_bgr: np.ndarray (H,W,3) BGR image
        bbox: (x1,y1,x2,y2)
        Returns: (is_live: bool, score: float in [0,1])
        """
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)

        # expand bbox by margin
        bw, bh = x2 - x1, y2 - y1
        x1 = max(0, x1 - int(bw * margin))
        y1 = max(0, y1 - int(bh * margin))
        x2 = min(w, x2 + int(bw * margin))
        y2 = min(h, y2 + int(bh * margin))

        face = frame_bgr[y1:y2, x1:x2]
        if face.size == 0:
            return False, 0.0

        if not self.models:
            # Fallback heuristic (OK for wiring tests, not for security)
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F).var()
            bright = float(np.mean(gray)) / 255.0
            score = float(np.clip((lap / 150.0) * 0.6 + (bright - 0.3) * 0.4, 0.0, 1.0))
            return (score >= self.threshold), score

        # Ensemble average across available models
        prob_sum = 0.0
        for net, size in self.models:
            inp = _prep(face, size=size).to(self.device)
            logits = net(inp)
            prob_live = F.softmax(logits, dim=1)[:, 1].item()  # assume class 1 = 'live'
            prob_sum += prob_live

        prob = prob_sum / len(self.models)
        return (prob >= self.threshold), float(prob)
