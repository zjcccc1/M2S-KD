"""Run DSEC-MOD training with a compatible local detector backend."""

import argparse
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import nn

from fusion import build_fusions
from train import main


class GatedDecoder(nn.Module):
    def __init__(self, decoder, deformable_conv):
        super().__init__()
        for layer in decoder.modules():
            if isinstance(layer, deformable_conv):
                layer.reset_parameters()
                layer.init_offset()
            elif isinstance(layer, nn.BatchNorm2d):
                layer.reset_parameters()
        self.decoder = decoder
        self.scale = nn.Parameter(torch.tensor([0.02]))

    def forward(self, feature):
        return self.scale.tanh() * self.decoder(feature)


def add_arguments(parser):
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument('--backend-root', type=Path,
                         help='Local detector project with DSEC-MOD support')
    backend.add_argument('--renet-root', dest='backend_root', type=Path,
                         help=argparse.SUPPRESS)
    parser.add_argument('--teacher', type=Path, required=True,
                        help='Trusted local multi-window teacher checkpoint')
    parser.add_argument('--event-15ms', type=Path)
    parser.add_argument('--event-30ms', type=Path)
    parser.add_argument('--event-50ms', type=Path)
    parser.add_argument('--num-workers', type=int, default=0)


def build(args):
    root = args.backend_root.expanduser().resolve()
    backend_files = (
        'src/datasets/dsec_event_roots.py', 'experiments/student30/model.py',
        'experiments/crosskd/models.py',
    )
    if not all((root / path).is_file() for path in backend_files):
        raise ValueError('--backend-root must contain the DSEC-MOD loader and detector adapters.')
    checkpoint_path = args.teacher.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    sys.path[0:0] = [str(root), str(root / 'src')]

    from datasets.dsec_event_roots import dsec_event_environment
    from datasets.init_dataset import get_dataset
    from experiments.crosskd.models import MODNetTeacherCrossKD
    from experiments.student30.model import MODNetStudent30
    from MOD_utils.model import load_coco_pretrained_model
    from network.DCN import DCN
    from opts import opts
    from trainer.MOD_Trainer import MODTrainLoss

    roots, _ = dsec_event_environment(
        root, (args.event_15ms, args.event_30ms, args.event_50ms))
    os.environ['RENET_INPUT_MODALITY'] = 'all'
    random.seed(args.seed)
    np.random.seed(args.seed)
    options = opts()
    opt = options.parse(['--dataset', 'dsec', '--batch_size', str(args.batch_size)])
    dataset = get_dataset('dsec')
    opt = options.update_dataset(opt, dataset)
    opt.dsec_event_roots = tuple(map(str, roots))
    for window, path in zip((15, 30, 50), roots):
        print(f'DSEC-MOD {window} ms event frames {path}', flush=True)

    student = MODNetStudent30('resnet', 101, 18, opt.branch_info, opt.head_conv, opt.K)
    student.fus = build_fusions(
        initial_event_weight=0.4, initial_bfe_scale=0.2, initial_alpha=0.15)
    student.deconv_layer_2 = GatedDecoder(student.deconv_layer_2, DCN)
    student = load_coco_pretrained_model(opt, student)

    teacher = MODNetTeacherCrossKD('resnet', 101, 18, opt.branch_info, opt.head_conv, opt.K)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint.get('state_dict', checkpoint)
    teacher.load_state_dict({
        key[7:] if key.startswith('module.') else key: value
        for key, value in state_dict.items()
    }, strict=True)
    teacher.eval().requires_grad_(False)

    loader = torch.utils.data.DataLoader(
        dataset(opt, 'train'), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=args.device.startswith('cuda'),
        drop_last=True,
    )
    detector_loss = MODTrainLoss(opt)

    def supervised_loss(prediction, batch):
        loss, _ = detector_loss(prediction, batch)
        return loss

    return student, teacher, loader, supervised_loss


if __name__ == '__main__':
    main(build, add_arguments)
