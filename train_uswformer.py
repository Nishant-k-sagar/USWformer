import os
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.cuda.amp import GradScaler, autocast

from uswformer import (
    USWformer, USWformerLoss,
    count_parameters, get_optimizer_and_scheduler,
    paired_augment,
)


class UIEDataset(Dataset):
    """Paired underwater image enhancement dataset."""
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

    def __init__(self, root_dir, img_size=256, augment=True):
        self.augment  = augment
        self.img_size = img_size

        inp_dir = Path(root_dir) / 'input'
        gt_dir  = Path(root_dir) / 'gt'

        self.pairs = []
        for f in sorted(inp_dir.iterdir()):
            if f.suffix.lower() in self.EXTENSIONS:
                gt_path = gt_dir / f.name
                if gt_path.exists():
                    self.pairs.append((str(f), str(gt_path)))

        if not self.pairs:
            raise ValueError(f'No paired images found in {root_dir}')
        print(f'Loaded {len(self.pairs)} pairs from {root_dir}')

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        inp_path, gt_path = self.pairs[idx]

        inp = Image.open(inp_path).convert('RGB')
        gt  = Image.open(gt_path).convert('RGB')

        inp = inp.resize((self.img_size, self.img_size), Image.BICUBIC)
        gt  = gt.resize((self.img_size, self.img_size), Image.BICUBIC)

        inp = T.ToTensor()(inp)
        gt  = T.ToTensor()(gt)

        if self.augment:
            inp, gt = paired_augment(inp, gt)

        return inp, gt


def psnr(pred, target, max_val=1.0):
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    return (20 * torch.log10(torch.tensor(max_val, device=pred.device)
                             / torch.sqrt(mse))).item()


def batch_psnr(preds, targets):
    return sum(psnr(p, t) for p, t in zip(preds, targets)) / len(preds)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    model.train()
    total_loss = 0.0

    for i, (inp, gt) in enumerate(loader):
        inp = inp.to(device, non_blocking=True)
        gt  = gt.to(device,  non_blocking=True)

        optimizer.zero_grad()

        with autocast():
            pred = model(inp)
            loss, components = criterion(pred, gt)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        if (i + 1) % 50 == 0:
            comp_str = ', '.join(f'{k}={v:.4f}' for k, v in components.items())
            print(f'  [Epoch {epoch} | Iter {i+1}/{len(loader)}] '
                  f'loss={loss.item():.4f} | {comp_str}')

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_psnr = 0.0

    for inp, gt in loader:
        inp  = inp.to(device, non_blocking=True)
        gt   = gt.to(device,  non_blocking=True)
        pred = model(inp)
        total_psnr += batch_psnr(pred, gt)

    return total_psnr / len(loader)


@torch.no_grad()
def enhance_and_save_all(model, input_dir, output_dir, img_size, device):
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    input_root = Path(input_dir)
    input_paths = sorted(
        p for p in input_root.rglob('*')
        if p.is_file() and p.suffix.lower() in exts
    )
    input_only_paths = [p for p in input_paths if p.parent.name.lower() == 'input']
    if input_only_paths:
        input_paths = input_only_paths

    if not input_paths:
        print(f'No images found to enhance in: {input_dir}')
        return 0

    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    for i, path in enumerate(input_paths, start=1):
        img = Image.open(path).convert('RGB')
        orig_size = img.size
        if img_size:
            img = img.resize((img_size, img_size), Image.BICUBIC)
        inp = T.ToTensor()(img).unsqueeze(0).to(device)

        pred = model(inp).squeeze(0).cpu().clamp(0.0, 1.0)
        out_img = TF.to_pil_image(pred)
        if img_size:
            out_img = out_img.resize(orig_size, Image.BICUBIC)
        rel_path = path.relative_to(input_root)
        out_path = Path(output_dir) / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_img.save(out_path)
        print(f'{i} enhanced')

    return len(input_paths)


def main(args):
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    train_dataset = UIEDataset(args.train_dir, img_size=args.img_size, augment=True)
    val_loader = None
    if args.val_dir:
        val_dataset = UIEDataset(args.val_dir, img_size=args.img_size, augment=False)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                                shuffle=False, num_workers=args.num_workers, pin_memory=True)
    else:
        print('Validation disabled (no --val_dir provided).')

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers, pin_memory=True)

    model = USWformer(in_channels=3,
                      base_channels=args.base_channels).to(device)
    print(f'Parameters: {count_parameters(model) / 1e6:.3f} M')

    criterion = USWformerLoss(lam1=2.0, lam2=3.0, lam3=1.0, lam4=2.5).to(device)

    optimizer, scheduler = get_optimizer_and_scheduler(
        model, lr=args.lr, epochs=args.epochs)

    scaler = GradScaler()

    start_epoch = 1
    best_psnr   = float('-inf')
    if args.resume and Path(args.resume).exists():
        ckpt        = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best_psnr   = ckpt.get('best_psnr', 0.0)
        print(f'Resumed from epoch {ckpt["epoch"]} | best PSNR={best_psnr:.2f}')

    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(start_epoch, args.epochs + 1):
        avg_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        if val_loader is not None:
            val_psnr = validate(model, val_loader, device)
            print(f'Epoch [{epoch}/{args.epochs}] '
                  f'loss={avg_loss:.4f} | val_PSNR={val_psnr:.2f} dB '
                  f'| lr={current_lr:.2e}')

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save({
                    'epoch':     epoch,
                    'model':     model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_psnr': best_psnr,
                }, Path(args.save_dir) / 'best_model.pth')
                print(f'  Saved best model (PSNR={best_psnr:.2f} dB)')
        else:
            print(f'Epoch [{epoch}/{args.epochs}] '
                  f'loss={avg_loss:.4f} | lr={current_lr:.2e}')

        if epoch % args.save_every == 0:
            torch.save({
                'epoch':     epoch,
                'model':     model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_psnr': best_psnr,
            }, Path(args.save_dir) / f'ckpt_epoch{epoch:04d}.pth')

    if args.generate_enhanced:
        if args.enhance_input_dir:
            enhance_input_dirs = [args.enhance_input_dir]
            enhance_output_dirs = [args.enhance_output_dir or str(Path(args.save_dir) / 'enhanced')]
        else:
            enhance_input_dirs = [str(Path(args.train_dir) / 'input')]
            if args.val_dir:
                enhance_input_dirs.append(str(Path(args.val_dir) / 'input'))

            base_out = Path(args.enhance_output_dir) if args.enhance_output_dir else Path(args.save_dir) / 'enhanced'
            enhance_output_dirs = [str(base_out / 'train')]
            if args.val_dir:
                enhance_output_dirs.append(str(base_out / 'val'))

        total_enhanced = 0
        for in_dir, out_dir in zip(enhance_input_dirs, enhance_output_dirs):
            enhanced_count = enhance_and_save_all(
                model=model,
                input_dir=in_dir,
                output_dir=out_dir,
                img_size=args.img_size,
                device=device,
            )
            total_enhanced += enhanced_count
            print(f'Enhanced images saved: {enhanced_count} -> {out_dir}')
        print(f'Total enhanced images saved: {total_enhanced}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('USWformer Training')
    parser.add_argument('--train_dir',     type=str,   required=True)
    parser.add_argument('--val_dir',       type=str,   default=None,
                        help='Optional validation dataset directory.')
    parser.add_argument('--save_dir',      type=str,   default='./checkpoints')
    parser.add_argument('--resume',        type=str,   default=None)
    parser.add_argument('--epochs',        type=int,   default=200)
    parser.add_argument('--batch_size',    type=int,   default=8)
    parser.add_argument('--img_size',      type=int,   default=256)
    parser.add_argument('--lr',            type=float, default=3e-4)
    parser.add_argument('--base_channels', type=int,   default=32)
    parser.add_argument('--save_every',    type=int,   default=10)
    parser.add_argument('--num_workers',   type=int,   default=0)
    parser.add_argument('--skip_enhanced', action='store_true',
                        help='Skip enhancement generation after training.')
    parser.add_argument('--enhance_input_dir', type=str, default=None,
                        help='Input folder for enhancement images. Defaults to val/input, else train/input.')
    parser.add_argument('--enhance_output_dir', type=str, default=None,
                        help='Output folder for enhanced images. Defaults to <save_dir>/enhanced.')
    args = parser.parse_args()
    args.generate_enhanced = not args.skip_enhanced
    main(args)