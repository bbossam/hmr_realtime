"""Optimized NLF wrapper — no TensorRT dependency.

Uses the manual hybrid pipeline with reduced SMPL fitter iterations (n_iter=1)
for ~1.5x speedup over the baseline detect_smpl_batched (n_iter=3).

With num_aug=1, postprocessing (scale_align, weighted_geometric_median)
are identity operations and are safely skipped.

Usage:
    from libs.hmr_optimized import NLFOptimized
    detector = NLFOptimized(config)
    detector.warmup(img.shape)
    result = detector.predict(frame_tensor)
"""

import math
import torch
import numpy as np
from libs.hmr import NLF


class NLFOptimized(NLF):
    """NLF with reduced SMPL fitter iterations for faster inference.

    Drop-in replacement for NLF. No external dependencies beyond base NLF.
    """

    def __init__(self, config, device="cuda", **kwargs):
        super().__init__(config, device, **kwargs)
        self._weights_initialized = False

    def _ensure_weights_initialized(self, img_shape):
        """Run detect_smpl_batched once to populate lazy weight tensors."""
        if not self._weights_initialized:
            image = torch.zeros(1, 3, img_shape[0], img_shape[1], device=self.device)
            with torch.inference_mode():
                self.model.detect_smpl_batched(image)
            self._weights_initialized = True

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, frame_batch):
        """Predict SMPL parameters using the optimized pipeline."""
        with torch.inference_mode():
            # 1. Detection
            boxes = self.model.detector.forward(
                frame_batch, 0.3, 0.7, 150, None, None, False, False
            )

            # 2. Camera setup
            n_images = frame_batch.shape[0]
            h, w_img = frame_batch.shape[2], frame_batch.shape[3]
            focal = max(h, w_img) / (2 * math.tan(math.radians(55.0 / 2)))

            intrinsic = torch.zeros(n_images, 3, 3, device=self.device)
            intrinsic[:, 0, 0] = focal
            intrinsic[:, 1, 1] = focal
            intrinsic[:, 0, 2] = w_img / 2
            intrinsic[:, 1, 2] = h / 2
            intrinsic[:, 2, 2] = 1
            distortion = torch.zeros(n_images, 5, device=self.device)
            camspace_up = torch.tensor([[0., -1., 0.]], device=self.device).expand(n_images, -1)

            n_box_per_image = [boxes[i].shape[0] for i in range(len(boxes))]
            total_boxes = sum(n_box_per_image)
            if total_boxes == 0:
                return None

            boxes_flat = torch.cat([boxes[i][:, :4] for i in range(len(boxes))])
            image_ids = torch.cat([
                torch.full((n,), i, device=self.device, dtype=torch.long)
                for i, n in enumerate(n_box_per_image)
            ])

            nbox_t = torch.tensor(n_box_per_image, device=self.device)
            intrinsic_per_box = intrinsic.repeat_interleave(nbox_t, 0)
            distortion_per_box = distortion.repeat_interleave(nbox_t, 0)
            camspace_up_per_box = camspace_up.repeat_interleave(nbox_t, 0)

            aug_rotflipmat = torch.eye(3, device=self.device, dtype=torch.float32).unsqueeze(0)
            aug_scales = torch.tensor([1.0], device=self.device, dtype=torch.float32)
            aug_gammas = torch.tensor([0.8], device=self.device, dtype=torch.float32)
            aug_should_flip = torch.tensor([False], device=self.device)

            # 3. Gamma-decode images (sRGB linearization)
            images_linear = (frame_batch.float() / 255) ** 2.2

            # 4. Crop
            crops, new_intrinsic, R = self.model._get_crops(
                images_linear, intrinsic_per_box, distortion_per_box, camspace_up_per_box,
                boxes_flat, image_ids,
                aug_rotflipmat, aug_scales, aug_gammas, 1
            )

            input_res = self.model.crop_model.input_resolution
            crops_flat = crops.reshape(-1, 3, input_res, input_res)
            n_cases = crops.shape[1]
            new_intrinsic_flat = new_intrinsic.reshape(-1, 3, 3)
            flip_flat = aug_should_flip.repeat_interleave(total_boxes, 0)

            # 5. Backbone features (original model, no TRT)
            features = self.model.crop_model.get_features(crops_flat.half())

            # 6. Heatmap decode + reconstruct
            w = self.model.weights['smpl']
            hh = self.model.crop_model.heatmap_head
            coords2d, coords3d, uncert = hh.decode_features_multi_same_weights(
                features, w, flip_flat
            )
            poses_flat, uncert_flat = hh.reconstruct_absolute(
                coords2d, coords3d, uncert, new_intrinsic_flat
            )

            # 7. Transform back to original camera space
            poses_flat = poses_flat.double()
            n_joints = poses_flat.shape[-2]
            poses = poses_flat.reshape(-1, n_cases, n_joints, 3)
            uncert_reshaped = uncert_flat.reshape(-1, n_cases, n_joints)
            poses_orig = torch.matmul(poses, R.double())
            poses3d_flat = poses_orig.transpose(0, 1).reshape(-1, n_joints, 3).float()
            uncert_out = uncert_reshaped.transpose(0, 1).reshape(-1, n_joints)

            # 8. SMPL fitting (n_iter=1 instead of 3, saves ~21ms)
            mean_poses = torch.mean(poses3d_flat, [-2], True)
            poses3d_centered = poses3d_flat - mean_poses
            nv = self.model.fitter_smpl.num_vertices
            nj = self.model.fitter_smpl.body_model.num_joints
            verts, joints = torch.split(poses3d_centered, [nv, nj], -2)
            v_unc, j_unc = torch.split(uncert_out, [nv, nj], -1)
            vw = torch.pow(v_unc, -1.5)
            vw = vw / torch.mean(vw, [-1], True)
            jw = torch.pow(j_unc, -1.5)
            jw = jw / torch.mean(jw, [-1], True)

            fit = self.model.fitter_smpl.fit(
                verts / 1000, joints / 1000, vw, jw,
                1, 10.0, 0.0, 0.0, None, False, True, False, False,
                None, None, None,
                ['pose_rotvecs', 'shape_betas', 'trans', 'joints', 'vertices'],
            )

            fit_verts = fit['vertices'] * 1000 + mean_poses
            fit_joints = fit['joints'] * 1000 + mean_poses
            pose_all = fit['pose_rotvecs']
            betas_all = fit['shape_betas']
            trans_all = fit['trans']

            fit_verts.div_(1000)
            fit_verts[:, :, 2].sub_(2.2)
            fit_joints.div_(1000)
            fit_joints[:, :, 2].sub_(2.2)

        return {
            'global_orient': pose_all[:, :3],
            'body_pose': pose_all[:, 3:66],
            'betas': betas_all,
            'transl': trans_all,
            'vertices': fit_verts,
            'vertices2d': torch.zeros(total_boxes, nv, 2, device=self.device),
            'joints': fit_joints,
            'boxes': boxes[0]
        }

    def warmup(self, input_shape=(1024, 1024, 3)):
        """Warmup the model. Populates lazy weights and warms up GPU kernels."""
        if not self._warmed_up:
            print("[NLF] Warming up (optimized mode)...")
            self._ensure_weights_initialized(input_shape)
            dummy = np.zeros(input_shape, dtype=np.float32)
            with torch.no_grad():
                _ = self.predict_single_image(dummy)
            self._warmed_up = True
            print("[NLF] Warmup complete (optimized mode)")
