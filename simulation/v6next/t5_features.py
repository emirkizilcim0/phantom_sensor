"""Amplitude descriptors for Transfer 05, copied verbatim from t4_signal.summary so live consumers (Pygame)
need not import the radio simulator. Equality with t4_signal is asserted by t5_features.check().
amplitude_features(a): a = packet magnitudes [N, 1000, 52] -> [N, 34] (= t4_signal.feature(...)[..., 34:])."""
import torch


def summary(z):
    # Frequency/time summaries preserve coherent changes and scale without an empty trial.
    x=z-z.mean(1,keepdim=True)
    scale=x.diff(dim=1).square().mean((1,2)).clamp_min(1.e-10).sqrt()
    x=x/scale[:,None,None]
    spec=torch.fft.rfft(x,dim=1,norm='ortho')[:,1:41]
    power=spec.abs().square().mean(-1)
    feat=[scale.log()[:,None],power[:,:12],power.mean(1,keepdim=True),power.amax(1,keepdim=True)]
    for n in (10,25,50,100,200):
        a=x.view(len(x),-1,n,x.size(-1)).mean(2)*n**.5
        e=a.square().mean(-1)
        feat.extend([e.mean(1,keepdim=True),e.max(1,keepdim=True).values,
                     (a[:,1:]*a[:,:-1]).mean((1,2))[:,None]])
        if n>=25:
            cov=(a@a.transpose(1,2))/a.shape[-1]
            feat.append(cov.square().mean((1,2))[:,None])
    f=torch.cat(feat,1)
    return torch.asinh(f)


def amplitude_features(a):
    a = torch.as_tensor(a, dtype=torch.float32)
    return summary(a / a.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-7))


def check():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "simulation"), str(root / "simulation/robot_testing"), str(root / "simulation/v6next")]
    import t4_signal
    g = torch.Generator().manual_seed(0)
    iq = torch.complex(torch.randn(10, 1000, 52, generator=g), torch.randn(10, 1000, 52, generator=g)) + 3
    a = t4_signal.feature(iq).view(-1, 68)[:, 34:]
    b = amplitude_features(iq.abs())
    d = float((a - b).abs().max())
    assert d == 0.0, d
    return d


if __name__ == "__main__":
    print("max diff vs t4_signal", check())
