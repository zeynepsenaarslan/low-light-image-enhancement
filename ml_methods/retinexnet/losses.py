"""RetinexNet losses (official TF code values; paper text values noted in comments)."""
import torch
import torch.nn.functional as F


def gradient(x, direction):
    """Absolute forward difference of a 1-channel map, same size as input (zero at last row/col).

    Equivalent to conv with [[0,0],[-1,1]] ('x') or its transpose ('y') followed by abs.
    """
    if direction == "x":
        d = x[..., :, 1:] - x[..., :, :-1]
        d = F.pad(d, (0, 1, 0, 0))
    else:
        d = x[..., 1:, :] - x[..., :-1, :]
        d = F.pad(d, (0, 0, 0, 1))
    return d.abs()


def ave_gradient(x, direction):
    return F.avg_pool2d(gradient(x, direction), 3, stride=1, padding=1)


def smooth(I, R):
    """Structure-aware illumination smoothness: |grad I| * exp(-10 * |grad R_gray|) (lambda_g = 10)."""
    R_gray = (0.299 * R[:, 0:1] + 0.587 * R[:, 1:2] + 0.114 * R[:, 2:3])
    return torch.mean(gradient(I, "x") * torch.exp(-10 * ave_gradient(R_gray, "x"))
                      + gradient(I, "y") * torch.exp(-10 * ave_gradient(R_gray, "y")))


def decom_loss(R_low, I_low, R_high, I_high, S_low, S_high):
    # Paper text: lambda_ir=0.001, lambda_is=0.1, lambda_g=10, lambda_ij=0.001 (i != j).
    # Official code additionally weights the reflectance-consistency term by 0.01.
    I_low3, I_high3 = I_low.expand_as(R_low), I_high.expand_as(R_high)
    recon_low = (R_low * I_low3 - S_low).abs().mean()
    recon_high = (R_high * I_high3 - S_high).abs().mean()
    mutual_low = (R_high * I_low3 - S_low).abs().mean()
    mutual_high = (R_low * I_high3 - S_high).abs().mean()
    equal_R = (R_low - R_high).abs().mean()
    return (recon_low + recon_high + 0.001 * mutual_low + 0.001 * mutual_high
            + 0.1 * smooth(I_low, R_low) + 0.1 * smooth(I_high, R_high) + 0.01 * equal_R)


def enhance_loss(R_low, I_delta, S_high):
    return (R_low * I_delta.expand_as(R_low) - S_high).abs().mean() + 3 * smooth(I_delta, R_low)
