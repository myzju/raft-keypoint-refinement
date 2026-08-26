import platform

import cv2
import matplotlib
import numpy as np
import torch
import torchvision
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small


def main() -> None:
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Torchvision: {torchvision.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"Matplotlib: {matplotlib.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    weights = Raft_Small_Weights.DEFAULT
    model = raft_small(weights=weights, progress=True).eval()
    image1 = torch.rand(1, 3, 128, 128)
    image2 = torch.rand(1, 3, 128, 128)
    image1, image2 = weights.transforms()(image1, image2)
    with torch.inference_mode():
        predictions = model(image1, image2, num_flow_updates=2)
    assert predictions[-1].shape == (1, 2, 128, 128)

    orb = cv2.ORB_create(nfeatures=100)
    test_image = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(test_image, (64, 64), 24, 255, 2)
    keypoints = orb.detect(test_image, None)
    print(f"RAFT smoke test: OK ({tuple(predictions[-1].shape)})")
    print(f"ORB smoke test: OK ({len(keypoints)} keypoints)")
    print(f"Pretrained weights: cached from {weights.url}")


if __name__ == "__main__":
    main()
