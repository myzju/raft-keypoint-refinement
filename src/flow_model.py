import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
from torchvision.utils import flow_to_image


class RaftSmallEstimator:
    def __init__(self) -> None:
        self.weights = Raft_Small_Weights.DEFAULT
        self.transforms = self.weights.transforms()
        self.model = raft_small(weights=self.weights, progress=False).eval()

    def predict(self, frame1_bgr: np.ndarray, frame2_bgr: np.ndarray) -> np.ndarray:
        frame1_rgb = cv2.cvtColor(frame1_bgr, cv2.COLOR_BGR2RGB)
        frame2_rgb = cv2.cvtColor(frame2_bgr, cv2.COLOR_BGR2RGB)
        tensor1 = torch.from_numpy(frame1_rgb).permute(2, 0, 1).unsqueeze(0)
        tensor2 = torch.from_numpy(frame2_rgb).permute(2, 0, 1).unsqueeze(0)
        tensor1, tensor2 = self.transforms(tensor1, tensor2)
        with torch.inference_mode():
            flow = self.model(tensor1, tensor2)[-1][0]
        return flow.permute(1, 2, 0).cpu().numpy()


def flow_to_bgr(flow: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(flow).permute(2, 0, 1)
    rgb = flow_to_image(tensor).permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
