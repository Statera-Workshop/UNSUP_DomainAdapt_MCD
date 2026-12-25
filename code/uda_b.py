"""uda_b.py - Phase 3 UNSUP B wave: unsupervised domain adaptation Crop36 -> Crop36-C, first-pass check (S).

    python p3/uda_b.py --model dan     # adda dan jan deep_coral mcd adabn drcn
Same setting as uda.py (fixed corruption, target labels never used, metric target test accuracy).
Reference: source-only model of the same network and budget (trained in this job); for ADDA and AdaBN the source
model before adaptation. Pass: training loss decreased and target accuracy above the reference.
The logged loss is the source classification loss (ADDA, AdaBN: of the source phase); adaptation terms are logged
under their own names.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import common, finish, loss_decreased, make_run, seed  # noqa: E402
from uda import K, Feat, accuracy, corrupt, sample, train_source  # noqa: E402

NOTES = {
    "adda": "ADDA (Tzeng et al. 2017): source model, then a target encoder initialised from it is trained to fool a "
            "feature discriminator (GAN loss, inverted labels); classifier frozen; 1:1 updates",
    "dan": "DAN (Long et al. 2015): CE + 1.0 multi-kernel MMD (5 Gaussian kernels around the median distance) on "
           "the bottleneck features",
    "jan": "JAN (Long et al. 2017): CE + 1.0 joint MMD over (bottleneck features, softmax) with product kernels",
    "deep_coral": "Deep CORAL (Sun & Saenko 2016): CE + 1.0 CORAL loss (squared Frobenius distance of feature "
                  "covariances / 4 d^2)",
    "mcd": "MCD (Saito et al. 2018): two classifiers; per iteration A) source CE, B) classifiers maximise their L1 "
           "discrepancy on target while keeping source CE, C) feature extractor minimises it (4 times)",
    "adabn": "AdaBN (Li et al. 2016): source model, then all BatchNorm statistics recomputed on the target images "
             "(no gradient step on target)",
    "drcn": "DRCN (Ghifary et al. 2016): shared encoder, source classification + 0.5 x reconstruction of target "
            "images (deconvolution decoder from the 128-d bottleneck)",
}


def mmd(x, y, kernels=5):
    z = torch.cat([x, y])
    d = torch.cdist(z, z) ** 2
    bw = d.detach().median().clamp_min(1e-6)
    k = sum(torch.exp(-d / (bw * 2 ** (i - kernels // 2))) for i in range(kernels))
    n = len(x)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def jmmd(fs, ps, ft, pt):
    def gram(a):
        d = torch.cdist(a, a) ** 2
        bw = d.detach().median().clamp_min(1e-6)
        return sum(torch.exp(-d / (bw * 2 ** (i - 2)) ) for i in range(5))
    k = gram(torch.cat([fs, ft])) * gram(torch.cat([ps, pt]))
    n = len(fs)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def coral(a, b):
    d = a.shape[1]
    ca, cb = torch.cov(a.T), torch.cov(b.T)
    return ((ca - cb) ** 2).sum() / (4 * d * d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--adapt-steps", type=int, default=1500, help="ADDA target adaptation steps")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    torch.manual_seed(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, _ = common.load_crops(dev)
    xs, ys = data["train"]
    xt = corrupt(xs)
    xte, yte = corrupt(data["test"][0]), data["test"][1]
    m = a.model
    run = make_run(f"uab_{m}", "UNSUP_B", "S-train", a.max_min)
    notes = NOTES[m] + f"; source {len(xs)} labelled, target {len(xt)} unlabelled corrupted, test {len(xte)}"
    step = 0
    if m in ("adda", "adabn"):
        feat, head = train_source(xs, ys, a.steps, a.bs, rng, dev, run=run)
        ref = accuracy(feat, head, xte, yte)
        if m == "adabn":
            for mod in feat.modules():
                if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    mod.reset_running_stats()
                    mod.momentum = None
            feat.train()
            with torch.no_grad():
                for i in range(0, len(xt), 512):
                    feat(xt[i:i + 512])
            acc = accuracy(feat, head, xte, yte)
        else:
            tfeat = copy.deepcopy(feat)
            feat.eval()
            disc = nn.Sequential(nn.Linear(128, 500), nn.ReLU(), nn.Linear(500, 500), nn.ReLU(),
                                 nn.Linear(500, 1)).to(dev)
            od = torch.optim.Adam(disc.parameters(), 1e-4, betas=(0.5, 0.999))
            ot = torch.optim.Adam(tfeat.parameters(), 1e-5, betas=(0.5, 0.999))
            for k in range(a.adapt_steps):
                with torch.no_grad():
                    fs = feat(sample(xs, a.bs, rng))
                ft = tfeat(sample(xt, a.bs, rng))
                dl = F.binary_cross_entropy_with_logits(
                    disc(torch.cat([fs, ft.detach()]))[:, 0],
                    torch.cat([torch.ones(a.bs), torch.zeros(a.bs)]).to(dev))
                od.zero_grad()
                dl.backward()
                od.step()
                gl = F.binary_cross_entropy_with_logits(disc(ft)[:, 0], torch.ones(a.bs, device=dev))
                ot.zero_grad()
                gl.backward()
                ot.step()
                if k % 25 == 0:
                    run.log(a.steps + k, disc=dl.item(), adv=gl.item())
                if run.out_of_time():
                    break
            acc = accuracy(tfeat, head, xte, yte)
            notes += f"; adaptation {k + 1} steps"
    else:
        f0, h0 = train_source(xs, ys, a.steps, a.bs, np.random.default_rng(s + 1), dev)
        ref = accuracy(f0, h0, xte, yte)
        del f0, h0
        feat = Feat().to(dev)
        head = nn.Linear(128, K).to(dev)
        params = list(feat.parameters()) + list(head.parameters())
        if m == "mcd":
            head2 = nn.Linear(128, K).to(dev)
            og = torch.optim.Adam(feat.parameters(), 1e-3)
            oc = torch.optim.Adam(list(head.parameters()) + list(head2.parameters()), 1e-3)
        elif m == "drcn":
            dec = nn.Sequential(nn.Linear(128, 128 * 4 * 4), nn.ReLU(), nn.Unflatten(1, (128, 4, 4)),
                                nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1),
                                nn.ReLU(), nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
                                nn.ConvTranspose2d(16, 1, 4, 2, 1), nn.Tanh()).to(dev)
            params += list(dec.parameters())
        if m != "mcd":
            opt = torch.optim.Adam(params, 1e-3)
        for step in range(a.steps):
            x, y = sample(xs, a.bs, rng, ys)
            xtb = sample(xt, a.bs, rng)
            if m == "mcd":
                cls = F.cross_entropy(head(feat(x)), y) + F.cross_entropy(head2(feat(x)), y)
                og.zero_grad()
                oc.zero_grad()
                cls.backward()
                og.step()
                oc.step()
                with torch.no_grad():
                    ft = feat(xtb)
                fsrc = feat(x).detach()
                dis = (F.softmax(head(ft), 1) - F.softmax(head2(ft), 1)).abs().mean()
                lb = F.cross_entropy(head(fsrc), y) + F.cross_entropy(head2(fsrc), y) - dis
                oc.zero_grad()
                lb.backward()
                oc.step()
                for _ in range(4):
                    ft = feat(xtb)
                    dc = (F.softmax(head(ft), 1) - F.softmax(head2(ft), 1)).abs().mean()
                    og.zero_grad()
                    dc.backward()
                    og.step()
                loss = cls / 2
                extra = {"discrepancy": dc.item()}
            else:
                fs, ft = feat(x), feat(xtb)
                out_s = head(fs)
                cls = F.cross_entropy(out_s, y)
                if m == "dan":
                    ad = mmd(fs, ft)
                elif m == "jan":
                    ad = jmmd(fs, F.softmax(out_s, 1), ft, F.softmax(head(ft), 1))
                elif m == "deep_coral":
                    ad = coral(fs, ft)
                else:
                    ad = 0.5 * F.mse_loss(dec(ft), xtb)
                tot = cls + ad
                opt.zero_grad()
                tot.backward()
                opt.step()
                loss = cls
                extra = {"adapt": float(ad)}
            if step % 25 == 0:
                run.log(step, loss=loss.item(), **extra)
            if run.out_of_time():
                break
        acc = accuracy(feat, head, xte, yte)
        notes += f"; {step + 1} steps, source-only reference with the same budget"
    conv = loss_decreased(run)
    ok = conv and acc > ref
    reason = "converged, target accuracy above the source-only model" if ok else \
        ("no loss decrease" if not conv else "target accuracy not above the source-only model")
    finish(run, "pass" if ok else "fail", reason, "target test accuracy", acc, ref, notes)


if __name__ == "__main__":
    main()
