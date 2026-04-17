import os
import argparse
from pathlib import Path

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image

from uswformer import USWformer


def load_image(path, img_size=None):
    img = Image.open(path).convert('RGB')
    orig_size = img.size
    if img_size:
        img = img.resize((img_size, img_size), Image.BICUBIC)
    return T.ToTensor()(img).unsqueeze(0), orig_size


def save_image(tensor, path, orig_size=None):
    img = TF.to_pil_image(tensor.squeeze(0).cpu().clamp(0.0, 1.0))
    if orig_size:
        img = img.resize(orig_size, Image.BICUBIC)
    img.save(path)


@torch.no_grad()
def enhance(model, inp_tensor, device):
    model.eval()
    return model(inp_tensor.to(device))


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    model = USWformer(in_channels=3,
                      base_channels=args.base_channels).to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    state = ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state)
    print(f'Loaded checkpoint: {args.checkpoint}')

    os.makedirs(args.output_dir, exist_ok=True)
    EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

    input_root = Path(args.input_dir)
    input_paths = sorted(
        p for p in input_root.rglob('*')
        if p.is_file() and p.suffix.lower() in EXTS
    )
    input_only_paths = [p for p in input_paths if p.parent.name.lower() == 'input']
    if input_only_paths:
        input_paths = input_only_paths
    print(f'Found {len(input_paths)} images to enhance.')

    for i, path in enumerate(input_paths, start=1):
        inp_tensor, orig_size = load_image(str(path), img_size=args.img_size)
        out_tensor = enhance(model, inp_tensor, device)
        rel_path = path.relative_to(input_root)
        out_path = Path(args.output_dir) / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_image(out_tensor, str(out_path), orig_size=orig_size)
        print(f'{i} enhanced')

    print('Done.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('USWformer Inference')
    parser.add_argument('--checkpoint',    type=str, required=True,
                        help='Path to trained .pth checkpoint')
    parser.add_argument('--input_dir',     type=str, required=True,
                        help='Directory of degraded input images')
    parser.add_argument('--output_dir',    type=str, default='./enhanced',
                        help='Directory to save enhanced outputs')
    parser.add_argument('--img_size',      type=int, default=256,
                        help='Resize inputs to this size; 0 = keep original')
    parser.add_argument('--base_channels', type=int, default=32,
                        help='Must match base_channels used during training')
    args = parser.parse_args()

    if args.img_size == 0:
        args.img_size = None

    main(args)