# Multi-Window Distillation for Single-Window RGB–Event Moving Object Detection

PyTorch training code for M2S-KD.

## Setup

Create a Python 3 environment and install the dependencies.

```bash
python -m pip install -r requirements.txt
```

## Training

Prepare [DSEC-MOD](https://github.com/ZZY-Zhou/RENet#dataset), a local multi-window teacher checkpoint, and the COCO initialization files. Point `--backend-root` to a local detector project with the DSEC-MOD loader and the teacher and student adapters.

```bash
python dsec_setup.py --backend-root /path/to/detector --teacher /path/to/teacher.pth --output student.pth
```

The checkout should contain `data/DSEC/DSEC-GT.pkl`, `data/DSEC/RGB-images`, and both COCO checkpoints under `experiment/modelzoo/`. Use `--event-15ms`, `--event-30ms`, and `--event-50ms` to point to the preprocessed event frames when they are stored outside the checkout's default data directories.

Set `--device`, `--epochs`, `--batch-size`, or `--lr` to adjust training. Run `python dsec_setup.py --help` for all options. To use a different detector, supply your own setup function with `python train.py --setup my_setup:build --output student.pth`.
