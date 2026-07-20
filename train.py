import argparse
import logging
import os
import random
import shutil
import sys
import time
import numpy as np
import torch
import gc
import torch.backends.cudnn as cudnn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from dataloaders.dataset_YNet import (BaseDataSets, RandomGenerator, TwoStreamBatchSampler, WeakStrongAugment)
from networks.vision_transformer import SwinUnet as ViT_seg
from networks.unet import UNet
from networks.config import get_config
from utils import losses, ramps
from val_2D import test_single_volume
from collections import defaultdict, deque
from scipy.ndimage import distance_transform_edt
from torch import nn
from torch import Tensor
import torch.nn.functional as F

gc.collect()
torch.cuda.empty_cache()
parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../../data/ACDC', help='Name of Experiment')
parser.add_argument('--exp', type=str,
                    default='baseline', help='experiment_name')
parser.add_argument('--model_1', type=str,
                    default='unet', help='model1_name')
parser.add_argument('--model_2', type=str,
                    default='swin_unet', help='model2_name')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=12,
                    help='batch_size per gpu')
parser.add_argument('--deterministic', type=int, default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01,
                    help='segmentation network learning rate')
parser.add_argument('--image_size', type=list, default=[224, 224],
                    help='patch size of network input')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--num_classes', type=int, default=4,
                    help='output channel of network')
parser.add_argument('--cfg', type=str,
                    default="./configs/swin_tiny_patch4_window7_224_lite.yaml",
                    help='path to config file', )
parser.add_argument("--opts", help="Modify config options by adding 'KEY VALUE' pairs. ",
                    default=None, nargs='+', )
parser.add_argument('--zip', action='store_true',
                    help='use zipped dataset instead of folder dataset')
parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, ''full: cache all data, ''part: sharding the dataset into nonoverlapping pieces and only cache one piece')
parser.add_argument('--resume', help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int,
                    help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true',
                    help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true',
                    help='Test throughput only')
# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=6,
                    help='labeled_batch_size per gpu')
parser.add_argument('--labeled_num', type=int, default=7,
                    help='labeled data')
# costs
parser.add_argument('--gpu', type=str, default='0', help='GPU to use')
parser.add_argument('--ema_decay', type=float, default=0.99, help='ema_decay')
parser.add_argument('--consistency_type', type=str,
                    default="mse", help='consistency_type')
parser.add_argument('--consistency', type=float,
                    default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float,
                    default=200.0, help='consistency_rampup')
# patch size
parser.add_argument('--patch_size', type=int, default=56, help='patch_size')
parser.add_argument('--h_size', type=int, default=4, help='h_size')
parser.add_argument('--w_size', type=int, default=4, help='w_size')
# top num
parser.add_argument('--top_num', type=int, default=4, help='top_num')
parser.add_argument('--dataset_name', type=str, default='ACDC', help='dataset_name')
parser.add_argument('--label_ratio', type=str, default='5%', help='label_ratio')
parser.add_argument('--liq_weight', type=float, default=0.1, help='weight for liquify supervised loss')
parser.add_argument('--tn_weight', type=float, default=0.1, help='weight for tangent-normal loss')
parser.add_argument('--tn_band_tau', type=float, default=5.0, help='boundary band width for TN loss')
parser.add_argument('--tn_rampup', type=float, default=5000.0, help='rampup iterations for TN loss')
args = parser.parse_args()
config = get_config(args)

label_num_mapping = {
    "ACDC": {'5%': 3, '10%': 7, '20%': 14, '100%': 70},
    "Prostate": {'5%': 2, '10%': 4, '20%': 7, '100%': 35},
    "Hippocampus": {'5%': 8, '10%': 16, '20%': 31, '100%': 156},
    "Vertebral": {'5%': 5, '10%': 10, '20%': 21, '100%': 106},
    "HepaticVessel": {'5%': 9, '10%': 18, '20%': 36, '100%': 181}, "ATLAS": {'5%': 2, '10%': 4, '20%': 7, '100%': 36},
    "WORD": {'5%': 4, '10%': 7, '20%': 14, '100%': 72},
    "KiPA22": {'5%': 2, '10%': 4, '20%': 8, '100%': 42},
    "BTCV": {'5%': 1, '10%': 2, '20%': 4, '100%': 18},
}


def patients_to_slices(dataset, patiens_num):
    ref_dict = None
    if "ACDC" in dataset:
        ref_dict = {"1": 34, "3": 68, "7": 136,
                    "14": 256, "21": 396, "28": 512, "35": 664, "70": 1312}
    elif "Prostate" in dataset:
        ref_dict = {"2": 47, "4": 111, "7": 191,
                    "11": 306, "14": 391, "18": 478, "35": 940}
    elif "Hippocampus" in dataset:
        ref_dict = {"8": 288, "16": 581, "31": 1115, "156": 5559}
    elif "Vertebral" in dataset:
        ref_dict = {"5": 63, "10": 123, "21": 261, "103": 1302}
    elif "HepaticVessel" in dataset:
        ref_dict = {"9": 926, "18": 1708, "36": 3251, "181": 12881}
    elif "ATLAS" in dataset:
        ref_dict = {"2": 120, "4": 272, "7": 528, "36": 2864}
    elif "WORD" in dataset:
        ref_dict = {"4": 874, "7": 1359, "14": 2767, "72": 14412}
    elif "BTCV" in dataset:
        ref_dict = {"1": 143, "2": 236, "4": 476, "18": 2320}
    elif "KiPA22" in dataset:
        ref_dict = {"2": 364, "4": 875, "8": 1642, "42": 8358}
    else:
        print("patients_to_slices——Error")

    return ref_dict[str(patiens_num)]


if "ACDC" in args.root_path:
    args.labeled_num = label_num_mapping["ACDC"][args.label_ratio]
    args.num_classes = 4
    args.dataset_name = "ACDC"
elif "Prostate" in args.root_path:
    args.labeled_num = label_num_mapping["Prostate"][args.label_ratio]
    args.num_classes = 2
    args.dataset_name = "Prostate"
elif "Hippocampus" in args.root_path:
    args.labeled_num = label_num_mapping["Hippocampus"][args.label_ratio]
    args.num_classes = 3
    args.dataset_name = "Hippocampus"
elif "Vertebral" in args.root_path:
    args.labeled_num = label_num_mapping["Vertebral"][args.label_ratio]
    args.num_classes = 20
    args.dataset_name = "Vertebral"
elif "ATLAS" in args.root_path:
    args.labeled_num = label_num_mapping["ATLAS"][args.label_ratio]
    args.num_classes = 3
    args.dataset_name = "ATLAS"
elif "WORD" in args.root_path:
    args.labeled_num = label_num_mapping["WORD"][args.label_ratio]
    args.num_classes = 17
    args.dataset_name = "WORD"
elif "BTCV" in args.root_path:
    args.labeled_num = label_num_mapping["BTCV"][args.label_ratio]
    args.num_classes = 14
    args.dataset_name = "BTCV"
elif "HepaticVessel" in args.root_path:
    args.labeled_num = label_num_mapping["HepaticVessel"][args.label_ratio]
    args.num_classes = 3
    args.dataset_name = "HepaticVessel"
elif "KiPA22" in args.root_path:
    args.labeled_num = label_num_mapping["KiPA22"][args.label_ratio]
    args.num_classes = 5
    args.dataset_name = "KiPA22"
else:
    print("Error")
    sys.exit(1)


def contiguity_pre_hook(module, inputs):
    """
    在 Conv2d/ConvTranspose2d/BatchNorm2d/GroupNorm 前，
    自动将所有非连续的 Tensor 转为 contiguous 并打印一次日志。
    返回的新 inputs 会替换原来的 inputs。
    """
    fixed = []
    for i, t in enumerate(inputs):
        if isinstance(t, Tensor) and not t.is_contiguous():
            print(
                f"[Auto-Fix] {module.__class__.__name__} input[{i}] was non-contiguous, fixing it. shape={tuple(t.shape)}")
            t = t.contiguous()
        fixed.append(t)
    # 返回一个 tuple，替换掉原来的 inputs
    return tuple(fixed)


def register_auto_fix_hooks(model: nn.Module):
    """
    给所有关键层注册前置钩子：Conv2d, ConvTranspose2d, BatchNorm2d, GroupNorm
    """
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d,
                          nn.BatchNorm2d, nn.GroupNorm)):
            # 注册前置钩子
            m.register_forward_pre_hook(contiguity_pre_hook)
    print("✅ Auto-fix contiguity pre-hooks registered on Conv2d/ConvTranspose2d/BatchNorm2d/GroupNorm")


def compute_sobel_gradients(tensor):
    """Compute normalized gradient vectors using Sobel operator"""
    device = tensor.device
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           dtype=torch.float32, device=device).view(1, 1, 3, 3) / 8.0
    tensor = tensor.unsqueeze(1)  # [B, 1, H, W]
    gx = F.conv2d(tensor, sobel_x, padding=1).squeeze(1)
    gy = F.conv2d(tensor, sobel_y, padding=1).squeeze(1)
    grad_norm = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
    gx_norm = gx / (grad_norm + 1e-8)
    gy_norm = gy / (grad_norm + 1e-8)
    return torch.stack([gx_norm, gy_norm], dim=1)  # [B, 2, H, W]


# ✅ 全局定义：基础网格生成
def get_base_grid(B, H, W, device):
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=device),
        torch.linspace(-1, 1, W, device=device),
        indexing='ij'
    )
    base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)  # [B, H, W, 2]
    return base_grid


# ✅ 全局定义：边界梯度一致性损失（BGC Loss）
def boundary_gradient_consistency(
        pred_orig,  # [B, C, H, W]
        pred_strong,  # [B, C, H, W]
        flow,  # [B, H, W, 2]
        label_orig,  # [B, H, W] ← 3D!
        band_tau=5.0,
        num_classes=4,
        weight=None
):
    device = pred_orig.device
    B, C, H, W = pred_orig.shape

    if weight is None:
        weight = torch.ones(B, H, W, device=device)

    # Step 1: 提取边界带（所有前景类别并集）
    boundary_union = torch.zeros(B, H, W, dtype=torch.bool, device=device)
    for c in range(1, num_classes):
        label_binary = (label_orig == c).long()
        _, band = distance_to_boundary(label_binary, band_tau)
        boundary_union |= (band > 0.5)

    if boundary_union.sum() == 0:
        return torch.tensor(0.0, device=device)

    # Step 2: 原始预测梯度方向
    pred_softmax = F.softmax(pred_orig, dim=1)
    _, pred_argmax = torch.max(pred_softmax, dim=1)

    grad_orig_total = torch.zeros(B, 2, H, W, device=device)
    for c in range(1, num_classes):
        mask = (pred_argmax == c) & boundary_union
        if mask.sum() == 0:
            continue
        p_c = pred_softmax[:, c, :, :]
        grad_c = compute_sobel_gradients(p_c)
        grad_orig_total += grad_c * mask.unsqueeze(1).float()

    grad_norm_orig = torch.sqrt((grad_orig_total ** 2).sum(dim=1, keepdim=True) + 1e-8)
    grad_orig_dir = grad_orig_total / grad_norm_orig

    # Step 3: 形变预测梯度方向 + 反向映射
    pred_strong_softmax = F.softmax(pred_strong, dim=1)
    _, pred_strong_argmax = torch.max(pred_strong_softmax, dim=1)

    grad_strong_total = torch.zeros(B, 2, H, W, device=device)
    for c in range(1, num_classes):
        mask = (pred_strong_argmax == c)
        if mask.sum() == 0:
            continue
        p_c = pred_strong_softmax[:, c, :, :]
        grad_c = compute_sobel_gradients(p_c)
        grad_strong_total += grad_c * mask.unsqueeze(1).float()

    grad_norm_strong = torch.sqrt((grad_strong_total ** 2).sum(dim=1, keepdim=True) + 1e-8)
    grad_strong_dir = grad_strong_total / grad_norm_strong

    # ✅ 关键：通过反向形变场建立边界对应

    base_grid = get_base_grid(B, H, W, device)
    reverse_grid = base_grid - flow
    reverse_grid = torch.clamp(reverse_grid, -1, 1)

    grad_strong_dir_mapped = F.grid_sample(
        grad_strong_dir,  # ✅ [B,2,H,W]
        reverse_grid,  # [B,H,W,2]
        mode='bilinear',
        align_corners=True,
        padding_mode='border'
    )  # ✅ 输出 [B,2,H,W]

    # Step 4: 梯度方向一致性约束
    cos_sim = (grad_orig_dir * grad_strong_dir_mapped).sum(dim=1)
    consistency_loss = (1.0 - cos_sim.abs()) * boundary_union.float() * weight
    loss = consistency_loss.sum() / (boundary_union.float().sum() + 1e-8)
    return loss


# ✅ 全局定义：TN Loss 辅助函数
def distance_to_boundary(label, band_tau=5.0):
    B, H, W = label.shape
    device = label.device
    boundary = torch.zeros(B, H, W, dtype=torch.bool)
    label_np = label.detach().cpu().numpy()
    for b in range(B):
        lbl = label_np[b]
        padded = np.pad(lbl, 1, mode='edge')
        center = padded[1:-1, 1:-1]
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = padded[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx]
            boundary[b] |= (center != neighbor)
    boundary_np = boundary.cpu().numpy()
    D = torch.zeros(B, H, W, dtype=torch.float32)
    for b in range(B):
        inv_boundary = 1 - boundary_np[b].astype(np.uint8)
        D[b] = torch.from_numpy(distance_transform_edt(inv_boundary)).float()
    D = D.to(device)
    band = (D < band_tau).float().to(device)
    return D, band


def tn_loss(p, D, band, weight, alpha=1.0, beta=1.0, eps=1e-8):
    device = p.device
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3,
                                                                                                          3) / 8.0
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3,
                                                                                                          3) / 8.0
    D = D.unsqueeze(1)
    Dx = F.conv2d(D, sobel_x, padding=1).squeeze(1)
    Dy = F.conv2d(D, sobel_y, padding=1).squeeze(1)
    norm_D = torch.sqrt(Dx ** 2 + Dy ** 2 + eps)
    n_x, n_y = Dx / norm_D, Dy / norm_D
    t_x, t_y = -n_y, n_x
    p = p.unsqueeze(1)
    px = F.conv2d(p, sobel_x, padding=1).squeeze(1)
    py = F.conv2d(p, sobel_y, padding=1).squeeze(1)
    grad_norm = torch.sqrt(px ** 2 + py ** 2 + eps)
    g_x, g_y = px / grad_norm, py / grad_norm
    dtp = torch.abs(t_x * px + t_y * py)
    cos_sim = torch.abs(n_x * g_x + n_y * g_y)
    denom = (band * weight).sum().clamp(min=eps)
    L_tan = (dtp * band * weight).sum() / denom
    L_nor = ((1 - cos_sim) * band * weight).sum() / denom
    return alpha * L_tan + beta * L_nor


def tn_loss_multiclass(logits, label_3d, num_classes, band_tau, alpha=1.0, beta=1.0):
    """
    logits: [B,C,H,W]
    label_3d: [B,H,W] long
    多类 TN 损失：对出现且 band 非空的前景类取平均
    """
    device = logits.device

    prob = F.softmax(logits, dim=1)  # [B,C,H,W]
    weight = torch.ones_like(label_3d, dtype=torch.float32, device=device)  # 可先全1

    total = torch.tensor(0.0, device=device)
    count = 0

    for c in range(1, num_classes):  # 通常跳过背景 0
        label_bin = (label_3d == c).long()
        if label_bin.sum().item() == 0:
            continue

        D, band = distance_to_boundary(label_bin, band_tau)
        if band.sum().item() == 0:
            continue

        p_c = prob[:, c, :, :]  # [B,H,W]
        total = total + tn_loss(p_c, D, band, weight, alpha=alpha, beta=beta)
        count += 1

    if count == 0:
        return torch.tensor(0.0, device=device)
    return total / float(count)


class RandomLiquify(torch.nn.Module):
    def __init__(self, num_points=8, radius_range=(30, 80), strength_range=(1.0, 3.0), max_dist=50):
        super().__init__()
        self.num_points = num_points
        self.radius_range = radius_range
        self.strength_range = strength_range
        self.max_dist = max_dist
        # 八方向
        self.directions = torch.tensor([
            [1, 0], [-1, 0], [0, 1], [0, -1],
            [1, 1], [-1, 1], [1, -1], [-1, -1]
        ], dtype=torch.float32)

    def forward(self, img, mask, back=False, save_grid=False, points=None):
        """
        img: [B,C,H,W]
        mask: [B,1,H,W] 或 None
        return: 形状与输入相同的增强后张量
        """
        if img.ndim == 3:
            B, H, W = img.shape
            img = img.unsqueeze(1).to(device='cuda')
            C = 1
        else:
            B, C, H, W = img.shape
        device = img.device

        # 生成标准网格 [-1,1]
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device),
            torch.linspace(-1, 1, W, device=device),
            indexing='ij'
        )
        grid = torch.stack((xx, yy), dim=-1)  # [H,W,2]
        grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)  # [B,H,W,2]
        b_flow = torch.zeros((B, H, W, 2), device=device)

        # 开始随机液化（每个样本独立）
        protect_radius = 0.12

        if points is not None:
            points = points.to(device)
            p = points.clone()
            p[:, :, 0] = (p[:, :, 0] / (W - 1)) * 2 - 1
            p[:, :, 1] = (p[:, :, 1] / (H - 1)) * 2 - 1

        for b in range(B):

            flow = torch.zeros((H, W, 2), device=device)

            valid_points = []

            while len(valid_points) < self.num_points:

                remain = self.num_points - len(valid_points)

                # 一次生成多一点随机点，提高效率
                rand_pts = torch.rand(remain * 4, 2, device=device) * 2 - 1

                if points is not None:
                    protect_pts = p[b]  # (K,2)

                    # 计算距离
                    diff = rand_pts[:, None, :] - protect_pts[None, :, :]
                    dist = torch.sqrt((diff ** 2).sum(-1))

                    valid_mask = (dist > protect_radius).all(dim=1)

                    rand_pts = rand_pts[valid_mask]

                valid_points.extend(rand_pts[:remain].tolist())

            valid_points = torch.tensor(valid_points, device=device)

            for i in range(self.num_points):
                x0, y0 = valid_points[i]
                direction = self.directions[random.randint(0, 7)].to(device)
                direction = direction / torch.norm(direction)
                dist = random.uniform(0.05, self.max_dist / W * 2)  # 归一化距离
                end = torch.tensor([x0, y0], device=device) + direction * dist
                radius = random.uniform(*self.radius_range) / (W / 2)
                strength = random.uniform(*self.strength_range)

                # 计算权重场
                dx = grid[b, :, :, 0] - x0
                dy = grid[b, :, :, 1] - y0
                r2 = dx ** 2 + dy ** 2
                weight = torch.exp(-r2 / (2 * (radius ** 2))) * strength
                flow[:, :, 0] += weight * (end[0] - x0)
                flow[:, :, 1] += weight * (end[1] - y0)

            b_flow[b] = flow

            # 添加位移场到 grid
            grid[b] = grid[b] + flow

        # 限制范围 [-1,1]
        grid = torch.clamp(grid, -1, 1)

        # 使用 grid_sample 做形变
        mode_img = 'bilinear'
        mode_mask = 'nearest'
        align_corners = True

        img_out = F.grid_sample(img, grid, mode=mode_img, align_corners=align_corners)
        if mask is not None:
            if mask.ndim == 3:
                mask = mask.unsqueeze(1).to(device='cuda')  # 从 [B,H,W] 变成 [B,1,H,W]
            mask_out = F.grid_sample(mask.float(), grid, mode=mode_mask, align_corners=align_corners)
            mask_out = mask_out.squeeze(1).to(device='cuda').long()

            if back:
                return img_out, mask_out, b_flow  # 直接返回计算好的 flow
            elif save_grid:
                return img_out, mask_out, grid

            return img_out, mask_out
        else:
            return img_out

    def backward_warp(self, img_def, flow):
        """
        利用 forward 生成的 flow，将变形后的图像还原。

        Args:
            img_def: 变形后的图像 [B, C, H, W]
            flow: 在 forward 中生成的位移场 [B, H, W, 2]
                (注意: 这是归一化坐标系下的偏移，不是像素偏移)

        Returns:
            img_rec: 还原后的图像
        """
        B, C, H, W = img_def.shape
        device = img_def.device

        # 1. 生成标准的归一化网格 [-1, 1]
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device),
            torch.linspace(-1, 1, W, device=device),
            indexing='ij'
        )
        base_grid = torch.stack((xx, yy), dim=-1)  # [H, W, 2]
        base_grid = base_grid.unsqueeze(0).repeat(B, 1, 1, 1)  # [B, H, W, 2]

        # 2. 计算逆向网格：原位置 = 当前位置 - flow
        # 因为 forward 是 base_grid + flow = warped_grid
        # 所以 backward 是 warped_grid - flow = base_grid
        grid_inv = base_grid - flow

        # 3. 限制范围防止越界
        grid_inv = torch.clamp(grid_inv, -1, 1)

        # 4. 使用双线性插值采样还原
        img_rec = F.grid_sample(
            img_def,
            grid_inv,
            mode='bilinear',  # 如果 img_def 是分割图（硬标签），这里应改为 'nearest'
            padding_mode='border',  # 或 'zeros', 根据需求选择
            align_corners=True
        )
        return img_rec


class MemoryBank:
    def __init__(self, max_instances=10, num_classes=3):
        """
        max_instances: 每个类别最多保存多少个实例
        num_classes: 类别数（包括背景）
        """
        self.max_instances = max_instances
        self.num_classes = num_classes

        # 每个类别对应一个 FIFO 队列
        # 每个元素为 dict: { "center": ..., "mask": ..., "instance": ..., "image": ... }
        self.memory = {c: deque(maxlen=max_instances) for c in range(num_classes)}

        # 保存每个类别的平均中心点
        self.class_centers = {c: None for c in range(num_classes)}

    def update(self, label_batch, feature_batch=None, image_batch=None):
        """
        更新记忆库
        label_batch: [B, H, W] or [B, 1, H, W]
        feature_batch: [B, C, H, W], optional
        image_batch: [B, 1, H, W] or [B, H, W], optional —— 实例对应的图像（如深度图、强度图等）
        """
        if label_batch.dim() == 4:
            label_batch = label_batch.squeeze(1)  # -> [B, H, W]

        if image_batch is not None:
            if image_batch.dim() == 4:
                image_batch = image_batch.squeeze(1)  # 统一为 [B, H, W]

        for b in range(label_batch.size(0)):
            label = label_batch[b]
            feature = feature_batch[b] if feature_batch is not None else None
            image = image_batch[b] if image_batch is not None else None

            classes = torch.unique(label)
            for c in classes:
                if c == 0:  # 忽略背景
                    continue
                c = c.item()

                mask = (label == c)
                if mask.sum() == 0:
                    continue

                # 计算中心
                coords = torch.nonzero(mask, as_tuple=False).float()
                center = coords.mean(dim=0)  # [y, x]

                # 提取 instance 特征（如有）
                instance = None
                if feature is not None:
                    instance = feature * mask.unsqueeze(0)

                # 存储图像 patch（这里我们存储整图+mask，在合成时再裁剪）
                # 更高效方式是只存 masked image，但我们选择保留原始尺寸一致性
                stored_image = image[mask] if image is not None else None

                item = {
                    "center": center.detach().cpu(),
                    "mask": mask.detach().cpu(),
                    "instance": instance.detach().cpu() if instance is not None else None,
                    "image": image.detach().cpu() if image is not None else None,  # 完整图像
                }
                self.memory[c].append(item)

        # 更新平均中心点
        for c, samples in self.memory.items():
            if len(samples) > 0:
                centers = [s["center"] for s in samples]
                stacked = torch.stack(centers)
                self.class_centers[c] = stacked.mean(dim=0)
            else:
                self.class_centers[c] = None

    def get_class_center(self, c):
        """获取类别 c 的平均中心"""
        return self.class_centers.get(c, None)

    def sample_instances(self, num_per_class=1):
        """
        返回符合 SuperAssembler 要求的 instance_bank 格式：
            { c: [(image, mask, center), ...] }
        注意：image 是完整的图像张量（不是 patch），mask 是完整大小的布尔 mask
        """
        instance_bank = {}
        for c in range(1, self.num_classes):  # 从 1 开始跳过背景
            items = list(self.memory[c])
            if not items:
                continue

            n = min(num_per_class, len(items))
            selected = random.sample(items, n)

            instance_list = []
            for item in selected:
                img_full = item["image"]  # [H, W] 或 None
                mask_full = item["mask"]  # [H, W], bool 或 0/1
                center = item["center"]  # [2], [y, x]

                if img_full is None:
                    raise ValueError(f"Class {c}: image is None but required by SuperAssembler.")

                # 确保类型正确
                mask_bool = (mask_full > 0)
                instance_list.append((img_full.unsqueeze(0), mask_bool, center))

            instance_bank[c] = instance_list

        return instance_bank

    def __repr__(self):
        out = "MemoryBank summary:\n"
        for c in self.memory:
            out += f"  Class {c}: {len(self.memory[c])} samples, "
            if self.class_centers[c] is not None:
                out += f"mean center = {self.class_centers[c].numpy().round(2)}\n"
            else:
                out += "mean center = None\n"
        return out


def build_point_set(memory_bank, args):
    """
    调用 memory_bank 获取类别中心点，构建 [B, num_classes-1, 2] 的点集张量。
    先构建单份点集，再复制到整个 batch。
    """
    centers_for_class = []

    # 遍历每个前景类别 (跳过背景类 0)
    for c in range(1, args.num_classes):
        center = memory_bank.class_centers[c]

        # 如果该类别在记忆库中有记录，则使用其平均中心
        # 否则，使用一个默认值（例如 [0, 0]）作为占位符
        if center is not None:
            centers_for_class.append(center)
        else:
            centers_for_class.append(torch.tensor([0.0, 0.0]))

    # 将列表转换为 Tensor，形状: [num_classes-1, 2]
    single_tensor = torch.stack(centers_for_class)

    # 使用 expand 复制到整个 batch，形状: [args.batch_size, num_classes-1, 2]
    # expand 不会立即复制数据，而是创建一个视图，节省内存
    # 如果后续需要写入，可以使用 contiguous() 创建副本
    batch_tensor = single_tensor.unsqueeze(0).expand(args.batch_size, -1, -1)

    return batch_tensor


class SuperAssembler:
    def __init__(self, image_size=(224, 224)):
        """
        image_size: 输出拼装图像的尺寸 (H, W)
        """
        self.image_size = image_size

    def assemble(self, memory_bank, instance_bank, num_classes=3):
        """
        拼装一张带标签的合成图
        memory_bank: MemoryBank 对象（包含类中心）
        instance_bank: dict, 存每个类别的实例图像和mask，例如
            {
                c: [(image_tensor, mask_tensor, center_tensor), ...]
            }
        num_classes: 类别数量
        return: (assembled_image, assembled_label)
        """
        H, W = self.image_size
        assembled_image = torch.zeros((1, H, W), dtype=torch.float32)
        assembled_label = torch.zeros((H, W), dtype=torch.long)

        for c in range(1, num_classes):  # 跳过背景
            if c not in instance_bank or len(instance_bank[c]) == 0:
                continue
            if memory_bank.class_centers[c] is None:
                continue

            # 1️⃣ 随机挑选一个实例
            img, mask, center = random.choice(instance_bank[c])
            img, mask, center = img.clone(), mask.clone(), center.clone()
            img = img.squeeze(0) if img.dim() == 3 else img  # [H, W]
            mask = mask.squeeze(0)

            # 2️⃣ 计算目标偏移
            avg_center = memory_bank.class_centers[c]
            offset = avg_center - center  # [y, x]
            offset = offset.round().long()

            # 3️⃣ 平移 mask & 图像
            img_shifted = self._shift_tensor(img, offset, (H, W))
            mask_shifted = self._shift_tensor(mask, offset, (H, W))

            # 4️⃣ 把这个类放进拼装图（简单覆盖法）
            assembled_image[0][mask_shifted > 0] = img_shifted[mask_shifted > 0]
            assembled_label[mask_shifted > 0] = c

        return assembled_image, assembled_label

    def _shift_tensor(self, tensor, offset, size):
        """
        平移 tensor 并保持在画布范围内；
        若平移越界无法匹配尺寸，则直接裁剪 tensor 到目标大小。
        offset: (dy, dx)
        size: (H, W)
        """
        H, W = size
        shifted = torch.zeros((H, W), dtype=tensor.dtype, device=tensor.device)

        dy, dx = offset

        # ---- 目标坐标范围 ----
        y_start = max(0, dy)
        x_start = max(0, dx)
        y_end = min(H, dy + tensor.shape[-2])
        x_end = min(W, dx + tensor.shape[-1])

        # ---- 源坐标范围 ----
        src_y_start = max(0, -dy)
        src_x_start = max(0, -dx)
        src_y_end = src_y_start + (y_end - y_start)
        src_x_end = src_x_start + (x_end - x_start)

        # ✅ 检查尺寸一致性
        h_target = y_end - y_start
        w_target = x_end - x_start
        h_source = src_y_end - src_y_start
        w_source = src_x_end - src_x_start

        if (
                h_target > 0 and w_target > 0 and
                h_source > 0 and w_source > 0 and
                h_target == h_source and w_target == w_source
        ):
            # ✅ 可以安全平移
            shifted[y_start:y_end, x_start:x_end] = tensor[src_y_start:src_y_end, src_x_start:src_x_end]
        else:
            # ⚠️ 平移越界或尺寸不匹配 → 直接裁剪
            h_min = min(H, tensor.shape[-2])
            w_min = min(W, tensor.shape[-1])
            shifted[:h_min, :w_min] = tensor[:h_min, :w_min]

        return shifted.to(torch.float32)


def generate_pseudo_label(logits, threshold=0.7):
    """
    logits: [B, C, H, W]
    return:
        pseudo_label: long tensor [B, H, W]
        mask: 0/1 掩码 [B, H, W]
    """
    prob = F.softmax(logits, dim=1)  # 概率
    conf, pseudo = prob.max(dim=1)  # 最大概率值 + 对应类别
    mask = (conf >= threshold).float()  # 置信度掩码（伪标签有效区域）

    return pseudo, mask


def get_lique_mask(volumn, liqued_volumn, threshold=0.2):
    mse_score = F.mse_loss(volumn, liqued_volumn, reduction='none')

    conf, _ = mse_score.max(dim=1)
    mask = (conf >= threshold).float()
    mask = mask.unsqueeze(1)

    mask = F.interpolate(
        mask,
        size=[224, 224],  # (224,224)
        mode='nearest'
    )
    mask = mask.squeeze(1)

    return mask


def get_current_consistency_weight(epoch):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return args.consistency * ramps.sigmoid_rampup(epoch,
                                                   args.consistency_rampup)  # args.consistency=0.1 # args.consistency_rampup=200


def update_ema_variables(model, ema_model, alpha, global_step):
    # Use the true average until the exponential average is more correct
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)


def worker_init_fn(worker_id):
    random.seed(args.seed + worker_id)


def train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_iterations = args.max_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    model1 = UNet(in_chns=1, class_num=num_classes).cuda()
    model2 = ViT_seg(config, img_size=args.image_size, num_classes=args.num_classes).cuda()
    model2.load_from(config)

    register_auto_fix_hooks(model1)
    register_auto_fix_hooks(model2)

    db_train = BaseDataSets(base_dir=args.root_path, split="train", num=None, transform=transforms.Compose(
        [WeakStrongAugment(args.image_size)]))  # args.image_size=[224,224]
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path, args.labeled_num)  # args.labeled_num=7
    print("Train labeled {} samples".format(labeled_slice))

    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, batch_size,
                                          batch_size - args.labeled_bs)  # args.labeled_bs=8
    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=16, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    model1.train()
    model2.train()
    loader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=0)

    optimizer1 = optim.SGD(model1.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    optimizer2 = optim.SGD(model2.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    ce_loss = CrossEntropyLoss()
    dice_loss = losses.DiceLoss(num_classes)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(trainloader)))

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1

    best_performance1 = 0.0
    best_performance2 = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    memory_bank = MemoryBank(max_instances=10, num_classes=args.num_classes)
    assembler = SuperAssembler(image_size=(224, 224))
    liquify = RandomLiquify(num_points=6, max_dist=40)
    tn_w = args.tn_weight * ramps.sigmoid_rampup(iter_num, args.tn_rampup)

    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):

            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch_strong, label_batch_strong = sampled_batch['image_strong'], sampled_batch['label_strong']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()
            volume_batch_strong, label_batch_strong = volume_batch_strong.cuda(), label_batch_strong.cuda()

            #######################################
            with torch.no_grad():
                model1.eval()
                model2.eval()
                volume_batch_raw = sampled_batch['image_raw'].cuda()
                label_batch_raw = sampled_batch['label_raw'].cuda()
                memory_bank.update(label_batch_raw, image_batch=volume_batch_raw)
                instance_bank = memory_bank.sample_instances(num_per_class=5)

                assembled_img, assembled_lbl = assembler.assemble(memory_bank, instance_bank,
                                                                  num_classes=args.num_classes)
                assembled_img_m = assembled_img.unsqueeze(0).to(device='cuda')
                assembled_lbl_m = assembled_lbl.unsqueeze(0).to(device='cuda')  # [1, H, W]
                assembled_img_lique, assembled_label_batch_lique = liquify(assembled_img, assembled_lbl_m.long())
                assembled_img_lique = torch.clamp(assembled_img_lique, 0, 1)

                output_score_1_ori = model1(assembled_img_m)
                output_score_2 = model2(assembled_img_m)

                model1_score_tn = tn_loss_multiclass(
                    logits=output_score_1_ori,
                    label_3d=assembled_lbl_m,
                    num_classes=args.num_classes,
                    band_tau=args.tn_band_tau
                )
                model2_score_tn = tn_loss_multiclass(
                    logits=output_score_2,
                    label_3d=assembled_lbl_m,
                    num_classes=args.num_classes,
                    band_tau=args.tn_band_tau
                )
                # [B, H, W, 2]

                # Competitive Enhancement Strategy 竞争性增强策略损失
                model1_score_lb = ce_loss(output_score_1_ori, assembled_lbl_m) + dice_loss(
                    output_score_1_ori, assembled_lbl_m.unsqueeze(1))
                model2_score_lb = ce_loss(output_score_2, assembled_lbl_m) + dice_loss(
                    output_score_2, assembled_lbl_m.unsqueeze(1))

                model1_score = (model1_score_tn + model1_score_lb)
                model2_score = (model2_score_tn + model2_score_lb)

                # 将损失值取负（因为损失越小越好）
                negative_losses = torch.tensor([-model1_score.item(), -model2_score.item()])

                # 使用softmax函数转换为权重
                weights = F.softmax(negative_losses, dim=0)

                # 提取权重值
                model1_weight = weights[0].item()
                model2_weight = weights[1].item()

                model1.train()
                model2.train()
                #######################################

            center_point_list = build_point_set(memory_bank, args)

            outputs1 = model1(volume_batch.contiguous())
            outputs1_unlabel = outputs1[args.labeled_bs:]
            outputs_soft1 = torch.softmax(outputs1, dim=1)
            outputs1_max = torch.max(outputs_soft1.detach().clone(), dim=1)[0]
            pseudo_outputs1 = torch.argmax(outputs_soft1[args.labeled_bs:].detach().clone(), dim=1, keepdim=False)

            outputs2 = model2(volume_batch_strong.contiguous())
            outputs2_unlabel = outputs2[args.labeled_bs:]
            outputs_soft2 = torch.softmax(outputs2, dim=1)
            outputs2_max = torch.max(outputs_soft2.detach().clone(), dim=1)[0]
            pseudo_outputs2 = torch.argmax(outputs_soft2[args.labeled_bs:].detach().clone(), dim=1, keepdim=False)

            # lique augmentation

            volume_batch_strong_lique, label_batch_strong_lique, flow_strong = liquify(volume_batch_strong,
                                                                                       label_batch_strong, back=True,
                                                                                       save_grid=False,
                                                                                       points=center_point_list)
            volume_batch_lique, label_batch_lique, flow_weak = liquify(volume_batch, label_batch, back=True,
                                                                       save_grid=False, points=center_point_list)

            outputs1_lique = model1(volume_batch_lique.contiguous())
            outputs1_unlabel_lique = outputs1_lique[args.labeled_bs:]
            outputs_soft1_lique = torch.softmax(outputs1_lique, dim=1)
            outputs1_max = torch.max(outputs_soft1_lique.detach().clone(), dim=1)[0]
            pseudo_outputs1_lique = torch.argmax(outputs_soft1_lique[args.labeled_bs:].detach().clone(), dim=1,
                                                 keepdim=False)

            outputs2_lique = model2(volume_batch_strong_lique.contiguous())
            outputs2_unlabel_lique = outputs2_lique[args.labeled_bs:]
            outputs_soft2_lique = torch.softmax(outputs2_lique, dim=1)
            outputs2_max = torch.max(outputs_soft2_lique.detach().clone(), dim=1)[0]
            pseudo_outputs2_lique = torch.argmax(outputs_soft2_lique[args.labeled_bs:].detach().clone(), dim=1,
                                                 keepdim=False)

            # First Step Loss
            loss1 = 0.5 * (ce_loss(outputs1[:args.labeled_bs], label_batch[:args.labeled_bs].long()) + dice_loss(
                outputs_soft1[:args.labeled_bs], label_batch[:args.labeled_bs].unsqueeze(1)))
            loss2 = 0.5 * (ce_loss(outputs2[:args.labeled_bs], label_batch_strong[:args.labeled_bs].long()) + dice_loss(
                outputs_soft2[:args.labeled_bs], label_batch_strong[:args.labeled_bs].unsqueeze(1)))
            pseudo_supervision1 = dice_loss(outputs_soft1[args.labeled_bs:],
                                            pseudo_outputs2.unsqueeze(1)) * model2_weight
            pseudo_supervision2 = dice_loss(outputs_soft2[args.labeled_bs:],
                                            pseudo_outputs1.unsqueeze(1)) * model1_weight
            # Second Step Loss
            if iter_num > 20000:
                loss3 = 0
                loss4 = 0
            else:
                loss3 = 0.5 * (ce_loss(outputs1_lique[:args.labeled_bs],
                                       label_batch_lique[:args.labeled_bs].long()) + dice_loss(
                    outputs_soft1_lique[:args.labeled_bs], label_batch_lique[:args.labeled_bs].unsqueeze(1)))
                loss4 = 0.5 * (ce_loss(outputs2_lique[:args.labeled_bs],
                                       label_batch_strong_lique[:args.labeled_bs].long()) + dice_loss(
                    outputs_soft2_lique[:args.labeled_bs], label_batch_strong_lique[:args.labeled_bs].unsqueeze(1)))
            pseudo_supervision3 = dice_loss(outputs_soft1_lique[args.labeled_bs:],
                                            pseudo_outputs2_lique.unsqueeze(1)) * model2_weight
            pseudo_supervision4 = dice_loss(outputs_soft2_lique[args.labeled_bs:],
                                            pseudo_outputs1_lique.unsqueeze(1)) * model1_weight

            # 边界梯度（切法线）一致性损失,边界以model1与model2为准分开计算一次

            bgc_loss_1 = boundary_gradient_consistency(
                pred_orig=outputs1[args.labeled_bs:],
                pred_strong=outputs2_lique[args.labeled_bs:],
                flow=flow_strong[args.labeled_bs:],
                label_orig=pseudo_outputs1,
                band_tau=args.tn_band_tau,
                num_classes=args.num_classes
            )

            bgc_loss_2 = boundary_gradient_consistency(
                pred_orig=outputs1[args.labeled_bs:],
                pred_strong=outputs2_lique[args.labeled_bs:],
                flow=flow_strong[args.labeled_bs:],
                label_orig=pseudo_outputs2_lique,
                band_tau=args.tn_band_tau,
                num_classes=args.num_classes
            )

            # 按照各自模型的权重分配一致性权重
            bgc_loss = model1_weight * bgc_loss_1 + model2_weight * bgc_loss_2
            # Total Loss

            consistency_weight = get_current_consistency_weight(iter_num // 150)
            model1_loss = loss1 + 2 * loss3 + 2 * consistency_weight * (
                        pseudo_supervision1 + pseudo_supervision3) + bgc_loss * 0.1
            model2_loss = loss2 + 2 * loss4 + 2 * consistency_weight * (
                        pseudo_supervision2 + pseudo_supervision4) + bgc_loss * 0.1
            loss = model1_loss + model2_loss

            optimizer1.zero_grad()
            optimizer2.zero_grad()
            loss.backward()
            optimizer1.step()
            optimizer2.step()

            iter_num = iter_num + 1
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9

            for param_group in optimizer1.param_groups:
                param_group['lr'] = lr_
            for param_group in optimizer2.param_groups:
                param_group['lr'] = lr_

            writer.add_scalar('lr', lr_, iter_num)
            writer.add_scalar('consistency_weight/consistency_weight', consistency_weight, iter_num)
            writer.add_scalar('loss/model1_loss', model1_loss, iter_num)
            writer.add_scalar('loss/model2_loss', model2_loss, iter_num)
            logging.info(
                'iteration %d : model1 loss : %f model2 loss : %f' % (iter_num, model1_loss.item(), model2_loss.item()))

            if iter_num > 0 and iter_num % 200 == 0:
                model1.eval()
                metric_list = []

                for i_batch, sampled_batch in enumerate(loader):
                    metric_i = test_single_volume(sampled_batch["image"], sampled_batch["label"], model1,
                                                  classes=num_classes, patch_size=args.image_size)
                    # 保留 None，后面再过滤
                    metric_list.append(metric_i)

                # 过滤掉 None 或非法结果
                valid_metrics = [m for m in metric_list if m is not None and all(v is not None for v in m)]

                if len(valid_metrics) > 0:
                    # 转成 NumPy 数组计算平均
                    metric_array = np.array(valid_metrics, dtype=float)
                    metric_mean = np.mean(metric_array, axis=0)
                else:
                    # 若全是 None，则返回全零数组
                    metric_mean = np.zeros((num_classes - 1, 2))

                # 写入 tensorboard
                for class_i in range(num_classes - 1):
                    writer.add_scalar(f'info/model1_val_{class_i + 1}_dice', metric_mean[class_i, 0], iter_num)
                    writer.add_scalar(f'info/model1_val_{class_i + 1}_hd95', metric_mean[class_i, 1], iter_num)

                performance1 = np.mean(metric_mean, axis=0)[0]
                mean_hd951 = np.mean(metric_mean, axis=0)[1]

                writer.add_scalar('info/model1_val_mean_dice', performance1, iter_num)
                writer.add_scalar('info/model1_val_mean_hd95', mean_hd951, iter_num)

                if performance1 > best_performance1:
                    best_performance1 = performance1
                    save_mode_path = os.path.join(snapshot_path,
                                                  f'model1_iter_{iter_num}_dice_{round(best_performance1, 4)}.pth')
                    save_best = os.path.join(snapshot_path, f'{args.model_1}_best_model.pth')
                    # torch.save(model1.state_dict(), save_mode_path)
                    torch.save(model1.state_dict(), save_best)

                logging.info(
                    f'iteration {iter_num} : model1_mean_dice : {performance1:.6f} model1_mean_hd95 : {mean_hd951:.6f}')
                model1.train()

                model2.eval()
                metric_list = []

                for i_batch, sampled_batch in enumerate(loader):
                    metric_i = test_single_volume(sampled_batch["image"], sampled_batch["label"], model2,
                                                  classes=num_classes, patch_size=args.image_size)
                    # 保留 None，后面再过滤
                    metric_list.append(metric_i)

                # 过滤掉 None 或非法结果
                valid_metrics = [m for m in metric_list if m is not None and all(v is not None for v in m)]

                if len(valid_metrics) > 0:
                    # 转成 NumPy 数组计算平均
                    metric_array = np.array(valid_metrics, dtype=float)
                    metric_mean = np.mean(metric_array, axis=0)
                else:
                    # 若全是 None，则返回全零数组
                    metric_mean = np.zeros((num_classes - 1, 2))

                # 写入 tensorboard
                for class_i in range(num_classes - 1):
                    writer.add_scalar(f'info/model2_val_{class_i + 1}_dice', metric_mean[class_i, 0], iter_num)
                    writer.add_scalar(f'info/model2_val_{class_i + 1}_hd95', metric_mean[class_i, 1], iter_num)

                performance2 = np.mean(metric_mean, axis=0)[0]
                mean_hd951 = np.mean(metric_mean, axis=0)[1]

                writer.add_scalar('info/model2_val_mean_dice', performance1, iter_num)
                writer.add_scalar('info/model2_val_mean_hd95', mean_hd951, iter_num)

                if performance2 > best_performance2:
                    best_performance2 = performance2
                    save_mode_path = os.path.join(snapshot_path,
                                                  f'model1_iter_{iter_num}_dice_{round(best_performance2, 4)}.pth')
                    save_best = os.path.join(snapshot_path, f'{args.model_2}_best_model.pth')
                    # torch.save(model2.state_dict(), save_mode_path)
                    torch.save(model2.state_dict(), save_best)

                logging.info(
                    f'iteration {iter_num} : model1_mean_dice : {performance1:.6f} model1_mean_hd95 : {mean_hd951:.6f}')
                model2.train()

            if iter_num >= max_iterations:
                break
            time1 = time.time()
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    snapshot_path = "../model/{}_{}_{}_labeled".format(args.dataset_name, args.exp, args.labeled_num)
    file_name = os.path.basename(__file__)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    shutil.copy('../code/{}'.format(file_name), snapshot_path)
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    train(args, snapshot_path)
