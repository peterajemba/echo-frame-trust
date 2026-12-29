"""A small 2D U-Net for apical-view segmentation (background, LV, myocardium, LA) and
helpers to train an ensemble on CPU. Deliberately plain: the paper is about the trust
layer, not the segmenter."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, n_classes=4, base=16, depth=4, p_drop=0.1):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([_block(1, ch[0])] + [_block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([_block(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.drop = nn.Dropout2d(p_drop)
        self.head = nn.Conv2d(ch[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = self.drop(skips.pop())
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


def _dice_loss(logits, y, n_classes):
    p = logits.softmax(1)
    oh = F.one_hot(y, n_classes).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    return 1 - ((2 * inter + 1) / (den + 1))[1:].mean()


def train_unet(X, Y, seed=0, epochs=30, batch=16, lr=2e-3, n_classes=4, base=16, augment=True, log=None):
    """X: (N,H,W) float in [0,1]; Y: (N,H,W) int labels. Returns a trained model (eval mode)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = UNet(n_classes, base)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt = torch.from_numpy(X[:, None].astype(np.float32)); Yt = torch.from_numpy(Y.astype(np.int64))
    n = len(Xt)
    for ep in range(epochs):
        m.train(); perm = rng.permutation(n); tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb = Xt[idx], Yt[idx]
            if augment:
                g = torch.from_numpy(rng.uniform(0.8, 1.25, (len(idx), 1, 1, 1)).astype(np.float32))
                xb = (xb.clamp(1e-4, 1) ** g)                       # gamma jitter
                xb = xb * torch.from_numpy(rng.uniform(0.85, 1.15, (len(idx), 1, 1, 1)).astype(np.float32))
            out = m(xb)
            loss = F.cross_entropy(out, yb) + _dice_loss(out, yb, n_classes)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        sched.step()
        if log:
            log(f"seed {seed} epoch {ep + 1}/{epochs} loss {tot / n:.4f}")
    return m.eval()


@torch.no_grad()
def predict_proba(model, X, batch=32):
    """Softmax probabilities, shape (N, C, H, W)."""
    outs = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch, None].astype(np.float32))
        outs.append(model(xb).softmax(1).numpy())
    return np.concatenate(outs)
