"""Train a student with M2S-KD and externally supplied detectors and data."""

import argparse
import importlib
from pathlib import Path

import torch

from m2s_kd import cross_head_distillation


def train_epoch(student, teacher, batches, supervised_loss, optimizer, device,
                kd_factor):
    student.train()
    teacher.eval().requires_grad_(False)
    total_loss = torch.zeros((), device=device)
    batch_count = 0

    for batch in batches:
        frames = [frame.to(device) for frame in batch['input']]
        batch = {key: value.to(device) for key, value in batch.items()
                 if torch.is_tensor(value)}
        batch['input'] = frames
        optimizer.zero_grad(set_to_none=True)
        student_predictions, student_features = student.forward_with_features(frames)
        with torch.no_grad():
            teacher_predictions, teacher_features = teacher.forward_with_features(frames)
        losses = cross_head_distillation(
            student_features, teacher_features, teacher.branch,
            teacher_predictions[0], batch['mask'], batch['index'], batch['index_all'],
        )
        kd_loss = losses['hm'] + losses['mov'] + 0.1 * losses['wh']
        detection_loss = supervised_loss(student_predictions[0], batch).mean()
        loss = detection_loss + kd_factor * kd_loss
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite student training loss.')
        loss.backward()
        optimizer.step()
        total_loss += loss.detach()
        batch_count += 1

    if batch_count == 0:
        raise ValueError('The training loader yielded no batches.')
    return (total_loss / batch_count).item()


def main(setup=None, configure_parser=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if setup is None:
        parser.add_argument('--setup', required=True, metavar='MODULE:FUNCTION',
                            help='Factory returning student, teacher, loader and supervised loss')
    if configure_parser is not None:
        configure_parser(parser)
    parser.add_argument('--output', type=Path, required=True,
                        help='New file for the trained student state dict')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=7)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--seed', type=int, default=317)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error('--epochs and --batch-size must be positive')
    if args.output.exists():
        parser.error(f'--output already exists: {args.output}')

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if setup is None:
        module_name, separator, factory_name = args.setup.partition(':')
        if not separator or not module_name or not factory_name:
            parser.error('--setup must be MODULE:FUNCTION')
        setup = getattr(importlib.import_module(module_name), factory_name)
    student, teacher, loader, supervised_loss = setup(args)
    student.to(device)
    teacher.to(device)
    if isinstance(supervised_loss, torch.nn.Module):
        supervised_loss.to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 15])

    for epoch in range(1, args.epochs + 1):
        kd_factor = min(1.0, epoch / 2.0)
        mean_loss = train_epoch(
            student, teacher, loader, supervised_loss, optimizer, device, kd_factor)
        scheduler.step()
        print(f'Epoch {epoch}/{args.epochs}  loss={mean_loss:.6f}', flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as checkpoint:
        torch.save(student.state_dict(), checkpoint)


if __name__ == '__main__':
    main()
