# train_csv.py
import torch.backends.cudnn as cudnn
cudnn.benchmark = False

import os, time, argparse, json
from torch.utils.data import DataLoader
import stlpips
from data.csv_rank_2afc import CSVRank2AFCDataset
from util.visualizer import Visualizer
from tqdm import tqdm

parser = argparse.ArgumentParser()
# === 新增：CSV 與影像路徑 ===
parser.add_argument('--images_root', type=str, required=True)
parser.add_argument('--csv_path', type=str, required=True)
parser.add_argument('--ref_name', type=str, default='', help='若不指定，會自動挑分數最小的當 ref')
parser.add_argument('--resize_w', type=int, default=0)
parser.add_argument('--resize_h', type=int, default=0)

# === 保留原有的重要參數 ===
parser.add_argument('--model', type=str, default='lpips')
parser.add_argument('--net', type=str, default='alex')
parser.add_argument('--variant', type=str, default='shift_tolerant')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--use_gpu', action='store_true')
parser.add_argument('--gpu_ids', type=int, nargs='+', default=[0])

parser.add_argument('--nThreads', type=int, default=4)
parser.add_argument('--nepoch', type=int, default=5)
parser.add_argument('--nepoch_decay', type=int, default=5)
parser.add_argument('--display_freq', type=int, default=64)
parser.add_argument('--print_freq', type=int, default=64)
parser.add_argument('--save_latest_freq', type=int, default=1000)
parser.add_argument('--save_epoch_freq', type=int, default=1)
parser.add_argument('--display_id', type=int, default=0)
parser.add_argument('--display_winsize', type=int, default=256)
parser.add_argument('--display_port', type=int, default=8001)
parser.add_argument('--use_html', action='store_true')
parser.add_argument('--checkpoints_dir', type=str, default='checkpoints')
parser.add_argument('--name', type=str, default='csv_rank')
parser.add_argument('--from_scratch', action='store_true')
parser.add_argument('--train_trunk', action='store_true')  # CPU 環境建議不要加
parser.add_argument('--train_plot', action='store_true')

opt = parser.parse_args()
opt.save_dir = os.path.join(opt.checkpoints_dir, opt.name)
os.makedirs(opt.save_dir, exist_ok=True)

# === 準備 Dataset ===
resize_to = None
if opt.resize_w > 0 and opt.resize_h > 0:
    resize_to = (opt.resize_w, opt.resize_h)

ref_name = opt.ref_name if opt.ref_name.strip() else None

train_ds = CSVRank2AFCDataset(
    images_root=opt.images_root,
    csv_path=opt.csv_path,
    ref_name=ref_name,          # 不給就自動找最小分數當 ref
    resize_to=resize_to,
    drop_equal=True,            # 分數相同的 pair 丟棄
    shuffle_pairs=True
)

data_loader = DataLoader(
    train_ds, 
    batch_size=opt.batch_size,
    shuffle=True, 
    # num_workers=opt.nThreads, 
    num_workers = 0,  # Windows 環境建議設為 0
    pin_memory=False
)
dataset = data_loader
dataset_size = len(train_ds)
D = (dataset_size + opt.batch_size - 1) // opt.batch_size

print(f'CSV pairs: {dataset_size} (ref={train_ds.ref_fname})')
visualizer = Visualizer(opt)

# === 初始化模型 ===
trainer = stlpips.Trainer()
trainer.initialize(model=opt.model, net=opt.net, variant=opt.variant, use_gpu=opt.use_gpu, is_train=True,
                   pnet_rand=opt.from_scratch, pnet_tune=opt.train_trunk, gpu_ids=opt.gpu_ids)

# === 訓練 ===
total_steps = 0
log_path = os.path.join(opt.save_dir, 'train_log.txt')
fid = open(log_path, 'w+', encoding='utf-8')

for epoch in range(1, opt.nepoch + opt.nepoch_decay + 1):
    epoch_start_time = time.time()
    for i, data in enumerate(tqdm(dataset, desc=f"Epoch {epoch}/{opt.nepoch + opt.nepoch_decay}")):
        iter_start_time = time.time()
        total_steps += opt.batch_size
        epoch_iter = total_steps - dataset_size * (epoch - 1)

        # stlpips.Trainer 期望 keys：ref, p0, p1, judge
        trainer.set_input(data)
        trainer.optimize_parameters()

        errors = trainer.get_current_errors()
        loss_str = ", ".join([f"{k}:{v:.4f}" for k,v in errors.items()])
        tqdm.write(f"[Epoch {epoch}][Iter {i}] {loss_str}")

        if total_steps % opt.display_freq == 0:
            visualizer.display_current_results(trainer.get_current_visuals(), epoch)

        if total_steps % opt.print_freq == 0:
            errors = trainer.get_current_errors()
            t = (time.time()-iter_start_time)/opt.batch_size
            t2o = (time.time()-epoch_start_time)/3600.
            t2 = t2o*D/(i+.0001)
            visualizer.print_current_errors(epoch, epoch_iter, errors, t, t2=t2, t2o=t2o, fid=fid)
            for key in errors.keys():
                visualizer.plot_current_errors_save(epoch, float(epoch_iter)/dataset_size,
                                                    opt, errors, keys=[key,], name=key, to_plot=opt.train_plot)
            if opt.display_id > 0:
                visualizer.plot_current_errors(epoch, float(epoch_iter)/dataset_size, opt, errors)

        if total_steps % opt.save_latest_freq == 0:
            print('saving the latest model (epoch %d, total_steps %d)' % (epoch, total_steps))
            trainer.save(opt.save_dir, 'latest')

    if epoch % opt.save_epoch_freq == 0:
        print('saving the model at the end of epoch %d, iters %d' % (epoch, total_steps))
        trainer.save(opt.save_dir, 'latest')
        trainer.save(opt.save_dir, epoch)

    print('End of epoch %d / %d \t Time Taken: %d sec' %
          (epoch, opt.nepoch + opt.nepoch_decay, time.time() - epoch_start_time))

    if epoch > opt.nepoch:
        trainer.update_learning_rate(opt.nepoch_decay)

trainer.save_done(True)
fid.close()
