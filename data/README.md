# Data preparation

Large datasets and third-party demonstration media are intentionally excluded from this repository.

## KITTI 2015 optical flow

Download the KITTI 2015 Scene Flow training package from the official KITTI website and arrange it as:

```text
data/KittiFlow/training/
├── image_2/
│   ├── 000000_10.png
│   ├── 000000_11.png
│   └── ...
└── flow_occ/
    ├── 000000_10.png
    └── ...
```

The evaluator uses Torchvision's `KittiFlow` loader. `image_2` should contain 400 images and `flow_occ` should contain 200 optical-flow ground-truth files.

## Optional two-frame demo

To run `run_demo.py` and `run_degradation.py`, provide:

```text
data/official_torchvision_sample/
├── pair1_frame1.png
├── pair1_frame2.png
├── pair2_frame1.png
└── pair2_frame2.png
```

Use consecutive frames from media you are permitted to redistribute or keep them local. These files are ignored by Git.

