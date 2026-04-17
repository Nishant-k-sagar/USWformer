import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.transforms.functional as TF
import random


class DWT(nn.Module):
    """2-D single-level Haar Discrete Wavelet Transform."""
    def forward(self, x):
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        LL = (x00 + x01 + x10 + x11) * 0.5
        LH = (-x00 - x01 + x10 + x11) * 0.5
        HL = (-x00 + x01 - x10 + x11) * 0.5
        HH = ( x00 - x01 - x10 + x11) * 0.5
        return LL, LH, HL, HH


class IDWT(nn.Module):
    """2-D single-level Haar Inverse DWT."""
    def forward(self, LL, LH, HL, HH):
        x00 = LL - LH - HL + HH
        x01 = LL - LH + HL - HH
        x10 = LL + LH - HL - HH
        x11 = LL + LH + HL + HH

        B, C, H, W = LL.shape
        out = torch.zeros(B, C, H * 2, W * 2, device=LL.device, dtype=LL.dtype)
        out[:, :, 0::2, 0::2] = x00
        out[:, :, 0::2, 1::2] = x01
        out[:, :, 1::2, 0::2] = x10
        out[:, :, 1::2, 1::2] = x11
        return out


class SWSA(nn.Module):
    """Sparse Wavelet Self-Attention."""
    def __init__(self, channels):
        super().__init__()
        C = channels

        def _qkv(c):
            return nn.Sequential(
                nn.Conv2d(c, c, kernel_size=1, bias=False),
                nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=False)
            )
        self.proj_q = _qkv(C)
        self.proj_k = _qkv(C)
        self.proj_v = _qkv(C)

        self.dwt = DWT()
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.ones(2))
        self.out_proj = nn.Conv2d(C, C, kernel_size=1, bias=False)

    def forward(self, x_normed, x_orig):
        B, C, H, W = x_normed.shape

        Q = self.proj_q(x_normed)
        K = self.proj_k(x_normed)
        V = self.proj_v(x_normed)

        Q_r = Q.reshape(B, C, H * W)
        K_r = K.reshape(B, C, H * W)
        V_r = V.reshape(B, C, H * W)

        attn = torch.bmm(Q_r, K_r.transpose(1, 2)) / self.alpha
        attn_2d = attn.unsqueeze(1)
        LL, LH, HL, HH = self.dwt(attn_2d)

        hf = torch.cat([HH, LH, HL], dim=1)
        SWSA_HF = F.relu(hf)

        SWSA_LF = F.softmax(
            LL.reshape(B, 1, -1), dim=-1
        ).reshape_as(LL)

        w = F.softmax(self.beta, dim=0)
        w1, w2 = w[0], w[1]

        hf_mean = SWSA_HF.mean(dim=1, keepdim=True)
        fused = w1 * hf_mean + w2 * SWSA_LF

        fused_full = F.interpolate(
            fused, size=(C, C), mode='bilinear', align_corners=False
        ).squeeze(1)

        S0 = torch.bmm(fused_full, V_r)
        S0 = S0.reshape(B, C, H, W)

        return x_orig + self.out_proj(S0)


class MWFN(nn.Module):
    """Multi-scale Wavelet Feed-Forward Network."""
    def __init__(self, channels, expansion=8 / 3):
        super().__init__()
        C_mid = int(channels * expansion)

        self.dwt = DWT()
        self.expand = nn.Conv2d(channels, C_mid, kernel_size=1, bias=False)
        self.contract = nn.Conv2d(16 * C_mid, channels, kernel_size=1, bias=False)

    def _all_bands(self, x):
        LL, LH, HL, HH = self.dwt(x)
        return torch.cat([LL, LH, HL, HH], dim=1), LL

    def forward(self, x_normed, x_orig):
        B, C, H, W = x_orig.shape

        feat = self.expand(x_normed)

        L1, LL1 = self._all_bands(feat)
        L2, LL2 = self._all_bands(LL1)
        L3, LL3 = self._all_bands(LL2)
        L4, _   = self._all_bands(LL3)

        ref_size = (L1.shape[-2], L1.shape[-1])
        L2u = F.interpolate(L2, size=ref_size, mode='bilinear', align_corners=False)
        L3u = F.interpolate(L3, size=ref_size, mode='bilinear', align_corners=False)
        L4u = F.interpolate(L4, size=ref_size, mode='bilinear', align_corners=False)

        L0 = torch.cat([L1, L2u, L3u, L4u], dim=1)
        L0 = self.contract(F.gelu(L0))

        L0 = F.interpolate(L0, size=(H, W), mode='bilinear', align_corners=False)
        return x_orig + L0


class SWTB(nn.Module):
    """Sparse Wavelet Transformer Block."""
    def __init__(self, channels):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.swsa  = SWSA(channels)
        self.mwfn  = MWFN(channels)

    def _apply_ln(self, x, norm):
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = norm(x)
        return x.permute(0, 3, 1, 2).contiguous()

    def forward(self, x):
        x_prime = self.swsa(self._apply_ln(x, self.norm1), x)
        x_out = self.mwfn(self._apply_ln(x_prime, self.norm2), x_prime)
        return x_out


class DownSample(nn.Module):
    """Pixel-unshuffle ×2 with 1×1 projection."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(downscale_factor=2)
        self.proj      = nn.Conv2d(in_ch * 4, out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        return self.proj(self.unshuffle(x))


class UpSample(nn.Module):
    """1×1 expansion with pixel-shuffle ×2."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.proj    = nn.Conv2d(in_ch, out_ch * 4, kernel_size=1, bias=False)
        self.shuffle = nn.PixelShuffle(upscale_factor=2)

    def forward(self, x):
        return self.shuffle(self.proj(x))


class EncoderLevel(nn.Module):
    """N SWTB blocks followed by downsampling."""
    def __init__(self, in_ch, out_ch, num_blocks):
        super().__init__()
        self.blocks = nn.Sequential(*[SWTB(in_ch) for _ in range(num_blocks)])
        self.down   = DownSample(in_ch, out_ch)

    def forward(self, x):
        feat = self.blocks(x)
        return feat, self.down(feat)


class DecoderLevel(nn.Module):
    """Upsample, skip concatenation, fusion, N SWTB blocks."""
    def __init__(self, in_ch, skip_ch, out_ch, num_blocks):
        super().__init__()
        self.up     = UpSample(in_ch, in_ch)
        self.fuse   = nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=1, bias=False)
        self.blocks = nn.Sequential(*[SWTB(out_ch) for _ in range(num_blocks)])

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:],
                              mode='bilinear', align_corners=False)
        x = self.fuse(torch.cat([x, skip], dim=1))
        return self.blocks(x)


class USWformer(nn.Module):
    """Hierarchical encoder-decoder for underwater image enhancement."""
    def __init__(self, in_channels=3, base_channels=32,
                 num_blocks=(1, 2, 3, 4)):
        super().__init__()
        C = base_channels

        self.patch_embed = nn.Conv2d(in_channels, C,
                                     kernel_size=3, padding=1, bias=False)

        self.enc1 = EncoderLevel(C,     C * 2, num_blocks[0])
        self.enc2 = EncoderLevel(C * 2, C * 4, num_blocks[1])
        self.enc3 = EncoderLevel(C * 4, C * 8, num_blocks[2])

        self.bottleneck = nn.Sequential(
            *[SWTB(C * 8) for _ in range(num_blocks[3])]
        )

        self.dec3 = DecoderLevel(C * 8, C * 4, C * 4, num_blocks[2])
        self.dec2 = DecoderLevel(C * 4, C * 2, C * 2, num_blocks[1])
        self.dec1 = DecoderLevel(C * 2, C,     C,     num_blocks[0])

        self.out_conv = nn.Conv2d(C, in_channels,
                                  kernel_size=3, padding=1, bias=False)

    def forward(self, inp):
        x0 = self.patch_embed(inp)

        s1, x1 = self.enc1(x0)
        s2, x2 = self.enc2(x1)
        s3, x3 = self.enc3(x2)

        xb = self.bottleneck(x3)

        d3 = self.dec3(xb, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        out = self.out_conv(d1) + inp
        return torch.clamp(out, 0.0, 1.0)


class PerceptualLoss(nn.Module):
    """VGG-19 perceptual loss."""
    def __init__(self):
        super().__init__()
        vgg = tv_models.vgg19(weights=tv_models.VGG19_Weights.DEFAULT)
        self.feat = nn.Sequential(*list(vgg.features)[:18]).eval()
        for p in self.feat.parameters():
            p.requires_grad = False

    def forward(self, pred, target):
        return F.l1_loss(self.feat(pred), self.feat(target))


class CharbonnierLoss(nn.Module):
    """Charbonnier robust loss."""
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps2 = eps ** 2

    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target).pow(2) + self.eps2))


class GradientLoss(nn.Module):
    """Sobel gradient domain loss."""
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1., 0., 1.],
                            [-2., 0., 2.],
                            [-1., 0., 1.]]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        ky = torch.tensor([[-1., -2., -1.],
                            [ 0.,  0.,  0.],
                            [ 1.,  2.,  1.]]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        self.register_buffer('kx', kx)
        self.register_buffer('ky', ky)

    def forward(self, pred, target):
        gx_p = F.conv2d(pred,   self.kx, padding=1, groups=3)
        gy_p = F.conv2d(pred,   self.ky, padding=1, groups=3)
        gx_t = F.conv2d(target, self.kx, padding=1, groups=3)
        gy_t = F.conv2d(target, self.ky, padding=1, groups=3)
        return F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)


class MSSSIM(nn.Module):
    """Multi-Scale SSIM loss."""
    def __init__(self, window_size=11, levels=5):
        super().__init__()
        self.ws      = window_size
        self.levels  = levels
        self.weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
        self._win    = self._make_gaussian(window_size)

    @staticmethod
    def _make_gaussian(size, sigma=1.5):
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g      = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g     /= g.sum()
        w2d    = g.unsqueeze(1) @ g.unsqueeze(0)
        return w2d.unsqueeze(0).unsqueeze(0)

    def _ssim(self, x, y):
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        B, C, H, W = x.shape
        win = self._win.repeat(C, 1, 1, 1).to(x.device)
        pad = self.ws // 2

        mu_x  = F.conv2d(x,     win, padding=pad, groups=C)
        mu_y  = F.conv2d(y,     win, padding=pad, groups=C)
        sg_x  = F.conv2d(x**2,  win, padding=pad, groups=C) - mu_x**2
        sg_y  = F.conv2d(y**2,  win, padding=pad, groups=C) - mu_y**2
        sg_xy = F.conv2d(x * y, win, padding=pad, groups=C) - mu_x * mu_y

        num = (2 * mu_x * mu_y + C1) * (2 * sg_xy + C2)
        den = (mu_x**2 + mu_y**2 + C1) * (sg_x + sg_y + C2)
        return (num / den).mean()

    def forward(self, pred, target):
        loss, x, y = 0.0, pred, target
        for i in range(self.levels):
            loss += self.weights[i] * (1.0 - self._ssim(x, y))
            if i < self.levels - 1:
                x = F.avg_pool2d(x, kernel_size=2)
                y = F.avg_pool2d(y, kernel_size=2)
        return loss


class USWformerLoss(nn.Module):
    """Combined loss function."""
    def __init__(self, lam1=2.0, lam2=3.0, lam3=1.0, lam4=2.5):
        super().__init__()
        self.perceptual  = PerceptualLoss()
        self.charbonnier = CharbonnierLoss()
        self.ms_ssim     = MSSSIM()
        self.gradient    = GradientLoss()
        self.lam = (lam1, lam2, lam3, lam4)

    def forward(self, pred, target):
        l1 = self.perceptual(pred,  target)
        l2 = self.charbonnier(pred, target)
        l3 = self.ms_ssim(pred,     target)
        l4 = self.gradient(pred,    target)
        total = (self.lam[0] * l1 + self.lam[1] * l2 +
                 self.lam[2] * l3 + self.lam[3] * l4)
        return total, {
            'perceptual':  l1.item(),
            'charbonnier': l2.item(),
            'ms_ssim':     l3.item(),
            'gradient':    l4.item(),
        }


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_optimizer_and_scheduler(model, lr=3e-4, epochs=200):
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1e-6)
    return opt, sch


def paired_augment(img, ref):
    if random.random() > 0.5:
        img, ref = TF.hflip(img), TF.hflip(ref)

    if random.random() > 0.5:
        img, ref = TF.vflip(img), TF.vflip(ref)

    if random.random() > 0.5:
        img = TF.adjust_contrast(img, random.uniform(0.8, 1.2))

    if random.random() > 0.5:
        img = torch.clamp(img + torch.randn_like(img) * 0.02, 0.0, 1.0)

    return img, ref


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device : {device}')

    model = USWformer(in_channels=3, base_channels=32).to(device)
    n = count_parameters(model)
    print(f'Params : {n / 1e6:.3f} M')

    x = torch.rand(1, 3, 256, 256, device=device)
    with torch.no_grad():
        out = model(x)
    print(f'Input  : {tuple(x.shape)}')
    print(f'Output : {tuple(out.shape)}  range=[{out.min().item():.3f}, {out.max().item():.3f}]')

    criterion = USWformerLoss().to(device)
    target = torch.rand_like(out)
    loss, comp = criterion(out, target)
    print(f'Loss   : {loss.item():.4f}')
    for k, v in comp.items():
        print(f'  {k:15s}: {v:.4f}')
