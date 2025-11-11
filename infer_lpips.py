# -*- coding: utf-8 -*-
import os, glob, argparse, csv
import numpy as np
from PIL import Image
import torch
import stlpips  # 你 repo 內的封裝（含 shift_tolerant）

def im_to_tensor(path, resize=None):
    img = Image.open(path).convert('RGB')
    if resize:
        img = img.resize(resize, Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0    # [0,1]
    arr = arr * 2.0 - 1.0                               # [-1,1]
    return torch.from_numpy(arr).permute(2,0,1).contiguous()  # [3,H,W]

@torch.no_grad()
def dist_lpips(net, ref_t, img_t):
    # ref_t/img_t: [B,3,H,W] in [-1,1]
    d = net.forward(ref_t, img_t)  # [B,1] 或 [B,1,1,1]
    return d.view(-1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True, help='訓練好的 .pth 權重')
    ap.add_argument('--net', default='alex', choices=['alex','vgg','squeeze'])
    ap.add_argument('--variant', default='shift_tolerant')  # 與訓練一致
    ap.add_argument('--use_gpu', action='store_true')
    ap.add_argument('--gpu_ids', type=int, nargs='+', default=[0])

    # 單張或批次
    ap.add_argument('--ref', required=True, help='參考影像路徑')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--img', help='要評分影像（單張）')
    g.add_argument('--img_dir', help='資料夾，批次評分')
    ap.add_argument('--exts', nargs='+', default=['png','jpg','jpeg','bmp','tif','tiff'])
    ap.add_argument('--resize_w', type=int, default=0)
    ap.add_argument('--resize_h', type=int, default=0)
    ap.add_argument('--out_csv', default='scores.csv', help='批次模式輸出 CSV')
    args = ap.parse_args()

    device = 'cuda' if (args.use_gpu and torch.cuda.is_available()) else 'cpu'
    resize = (args.resize_w, args.resize_h) if (args.resize_w>0 and args.resize_h>0) else None

    # 準備模型（與訓練一致）
    trainer = stlpips.Trainer()
    trainer.initialize(model='lpips', net=args.net, variant=args.variant,
                       use_gpu=(device=='cuda'), is_train=False,
                       pnet_rand=False, pnet_tune=False, gpu_ids=args.gpu_ids)
    # 載入權重
    ckpt = torch.load(args.weights, map_location=device)
    # 你的 repo 若有封裝 load_network，可以用；否則直接 load_state_dict
    if hasattr(trainer, 'load_network'):
        trainer.load_network(trainer.net, ckpt)
    else:
        trainer.net.load_state_dict(ckpt, strict=False)
    net = trainer.net.to(device).eval()

    # 讀 ref
    ref_t = im_to_tensor(args.ref, resize).unsqueeze(0).to(device)  # [1,3,H,W]

    if args.img:
        # 單張推論
        img_t = im_to_tensor(args.img, resize).unsqueeze(0).to(device)
        d = dist_lpips(net, ref_t, img_t).item()
        print(f"LPIPS(ref, img) = {d:.6f}")
    else:
        # 批次推論
        patterns = [os.path.join(args.img_dir, f'*.{e}') for e in args.exts]
        paths = sorted(sum([glob.glob(p) for p in patterns], []))
        # 排除 ref 本身
        paths = [p for p in paths if os.path.abspath(p) != os.path.abspath(args.ref)]
        if not paths:
            print("No images found to score.")
            return
        rows = []
        bs = 64
        for i in range(0, len(paths), bs):
            batch = paths[i:i+bs]
            ims = torch.stack([im_to_tensor(p, resize) for p in batch], dim=0).to(device)
            ref_b = ref_t.expand(ims.size(0), -1, -1, -1)
            d = dist_lpips(net, ref_b, ims).cpu().numpy().tolist()
            rows.extend([[os.path.basename(p), f"{x:.6f}"] for p, x in zip(batch, d)])

        os.makedirs(os.path.dirname(args.out_csv) or '.', exist_ok=True)
        with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['filename','D_ref_img'])
            w.writerows(rows)
        print(f"Saved: {args.out_csv}  (N={len(rows)})")

if __name__ == '__main__':
    main()
