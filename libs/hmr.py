"""NLF (Neural Localization Fields) base class for SMPL body pose estimation.

Stripped-down version containing only the NLF class — no HaMeR/EMOCA/WholeBody
dependencies. Suitable for standalone body-only inference.
"""

import os
import torch
import smplx
import numpy as np
from torch import nn

# Patch torchvision before loading any TorchScript models
import libs.torchvision_patch


class NLF(nn.Module):
    """Predict SMPL parameters using Neural Localization Fields (MPI)."""

    def __init__(self, config, device: str = "cuda", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.device = torch.device(device)
        self.config = config
        self.model = self._load_model()
        self.smpl = self._initialize_smpl_model()
        self._warmed_up = False

    def _load_model(self):
        """Load the pre-trained NLF TorchScript model."""
        model_path = os.path.join(self.config['smpl_root'], self.config['nlf_ckpt'])
        if os.path.exists(model_path):
            return torch.jit.load(model_path).to(self.device).eval()
        else:
            raise FileNotFoundError(f"NLF model not found: {model_path}")

    def _initialize_smpl_model(self):
        """Initialize the SMPL model for mesh generation."""
        return smplx.create(
            model_path=self.config['smpl_root'],
            model_type='smpl',
            gender=self.config['gender'],
            num_betas=self.config['num_betas'],
            ext='ext',
        ).to(self.device)

    def warmup(self, input_shape=(1024, 1024, 3)):
        """Warmup the model by running inference on dummy data."""
        if not self._warmed_up:
            print("[NLF] Warming up...")
            dummy_img = np.zeros(input_shape, dtype=np.float32)
            with torch.no_grad():
                _ = self.predict_single_image(dummy_img)
            self._warmed_up = True
            print("[NLF] Warmup complete")

    def predict_single_image(self, image):
        """Predict SMPL parameters from a single numpy image (H, W, 3)."""
        if isinstance(image, np.ndarray):
            image = torch.FloatTensor(image.transpose(2, 0, 1)).unsqueeze(0).to(
                self.device, non_blocking=True
            )
        return self.predict(image)

    def predict(self, frame_batch):
        """Predict SMPL parameters from a batch of image tensors (B, 3, H, W).

        Returns dict with keys: global_orient, body_pose, betas, transl,
        vertices, vertices2d, joints, boxes.  Returns None if no person detected.
        """
        with torch.inference_mode():
            pred = self.model.detect_smpl_batched(frame_batch)
            num_person = pred['betas'][0].shape[0]
            if num_person == 0:
                return None
            pred['vertices3d'][0].div_(1000)
            pred['vertices3d'][0][:, :, 2].sub_(2.2)
            pred['joints3d'][0].div_(1000)
            pred['joints3d'][0][:, :, 2].sub_(2.2)
        return {
            'global_orient': pred['pose'][0][:, :3],
            'body_pose': pred['pose'][0][:, 3:66],
            'betas': pred['betas'][0],
            'transl': pred['trans'][0],
            'vertices': pred['vertices3d'][0],
            'vertices2d': pred['vertices2d'][0],
            'joints': pred['joints3d'][0],
            'boxes': pred['boxes'][0],
        }

    def predict_smpl_mesh(self, smpl_params):
        """Generate SMPL mesh vertices and faces from parameters."""
        with torch.no_grad():
            smpl_output = self.smpl(
                body_pose=smpl_params['body_pose'],
                global_orient=smpl_params['global_orient'],
                betas=smpl_params['betas'],
                transl=smpl_params['transl'],
                return_verts=True,
                return_full_pose=True,
            )
        vertices = smpl_output.vertices.detach().cpu().numpy()
        faces = self.smpl.faces_tensor.detach().cpu().numpy()
        return vertices, faces
