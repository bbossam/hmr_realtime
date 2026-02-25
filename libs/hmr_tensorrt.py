"""Optimized NLF wrapper with TensorRT FP8/FP16 backbone.

Provides a hybrid pipeline: TRT-compiled EfficientNet backbone (dynamic batch
1-24) + reduced SMPL fitter iterations (n_iter=1 instead of 3).

Supports three backbone precision modes via the `precision` argument:
  - 'fp16' (default): FP16 TensorRT — broadest hardware support
  - 'fp8':  FP8 TensorRT  — requires Hopper/Blackwell GPU (compute >= 8.9)
  - 'fp4':  FP4 TensorRT  — requires Blackwell GPU (compute >= 12.0)

Uses ONNX export + native TensorRT API for FP8/FP4 support (torch_tensorrt's
torchscript IR does not support FP8/FP4 as enabled precisions).

Performance (3 people, 1280x720, RTX PRO 6000 Blackwell):
  - Baseline (detect_smpl_batched): ~72ms
  - This module (FP16): ~42ms (1.72x speedup)
  - Quality: 0.06 rad max pose diff, 3.6mm max vertex diff

Usage:
    from libs.hmr_tensorrt import NLFTensorRT
    detector = NLFTensorRT(config, precision='fp8')
    detector.warmup(img.shape)
    result = detector.predict(frame_tensor)
"""

import os
import math
import torch
import numpy as np
from libs.hmr import NLF


class NLFTensorRT(NLF):
    """NLF with TensorRT-compiled backbone and reduced SMPL fitter iterations.

    Drop-in replacement for NLF. Falls back to baseline if TRT compilation fails.
    """

    def __init__(self, config, device="cuda", precision='fp16', **kwargs):
        super().__init__(config, device, **kwargs)
        self._precision = precision
        self._trt_ready = False
        self._trt_engine = None
        self._trt_context = None
        self._trt_output_buf = None
        self._trt_last_batch = -1
        self._weights_initialized = False
        self._setup_trt()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _get_cache_path(self):
        model_path = os.path.join(self.config['smpl_root'], self.config['nlf_ckpt'])
        return model_path + f'.trt_{self._precision}.engine'

    def _get_onnx_path(self):
        model_path = os.path.join(self.config['smpl_root'], self.config['nlf_ckpt'])
        return model_path + '.backbone.onnx'

    def _setup_trt(self):
        """Build or load cached TRT engine for the backbone."""
        try:
            import tensorrt as trt
            self._trt = trt
        except ImportError:
            print("[TRT] tensorrt not installed, falling back to baseline")
            return

        cache_path = self._get_cache_path()

        # Try loading cached engine
        if os.path.exists(cache_path):
            try:
                self._load_engine(cache_path)
                print(f"[TRT] Loaded cached {self._precision.upper()} engine from {cache_path}")
                return
            except Exception as e:
                print(f"[TRT] Cache load failed ({e}), recompiling...")
                os.remove(cache_path)

        # Compile from scratch
        try:
            self._compile_backbone(cache_path)
        except Exception as e:
            print(f"[TRT] Backbone compilation failed: {e}")
            print("[TRT] Falling back to baseline NLF")
            import traceback
            traceback.print_exc()

    def _load_engine(self, engine_path):
        """Load a serialized TRT engine from disk."""
        trt = self._trt
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(engine_path, 'rb') as f:
            self._trt_engine = runtime.deserialize_cuda_engine(f.read())
        if self._trt_engine is None:
            raise RuntimeError("Failed to deserialize TRT engine")
        self._trt_context = self._trt_engine.create_execution_context()
        self._trt_ready = True

    def _export_onnx(self, onnx_path):
        """Export backbone (EfficientNet + heatmap layer) to ONNX."""
        backbone = self.model.crop_model.backbone
        effnet = getattr(backbone, '1')
        hh_layer = self.model.crop_model.heatmap_head.layer

        class _GetFeatures(torch.nn.Module):
            def __init__(self, effnet, hh_layer):
                super().__init__()
                self.effnet = effnet
                self.hh_layer = hh_layer

            def forward(self, inp):
                return self.hh_layer(self.effnet(2.0 * inp - 1.0))

        gf = _GetFeatures(effnet, hh_layer).to(self.device).half().eval()
        dummy = torch.randn(1, 3, 384, 384, device=self.device, dtype=torch.float16)

        print("[TRT] Tracing backbone for ONNX export...")
        with torch.inference_mode():
            traced = torch.jit.trace(gf, dummy)

        print("[TRT] Exporting ONNX...")
        torch.onnx.export(
            traced,
            dummy,
            onnx_path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch'},
                'output': {0: 'batch'},
            },
            opset_version=17,
            dynamo=False,
        )
        print(f"[TRT] ONNX exported to {onnx_path}")

    def _compile_backbone(self, cache_path):
        """Compile backbone to TRT engine via ONNX with specified precision."""
        trt = self._trt

        # Step 1: Export ONNX (shared across precisions)
        onnx_path = self._get_onnx_path()
        if not os.path.exists(onnx_path):
            self._export_onnx(onnx_path)

        # Step 2: Build TRT engine
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, logger)

        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                for i in range(parser.num_errors):
                    print(f"  ONNX parse error: {parser.get_error(i)}")
                raise RuntimeError("ONNX parsing failed")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB

        # Set precision flags
        prec = self._precision
        if prec in ('fp16', 'fp8', 'fp4'):
            config.set_flag(trt.BuilderFlag.FP16)
        if prec == 'fp8':
            config.set_flag(trt.BuilderFlag.FP8)
        if prec == 'fp4':
            config.set_flag(trt.BuilderFlag.FP4)

        # Dynamic batch profile (1-24 people)
        profile = builder.create_optimization_profile()
        profile.set_shape('input',
            (1, 3, 384, 384),
            (4, 3, 384, 384),
            (24, 3, 384, 384),
        )
        config.add_optimization_profile(profile)

        print(f"[TRT] Building {prec.upper()} engine (dynamic batch 1-24, this may take ~30s)...")
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TRT engine build failed")

        # Save to cache
        with open(cache_path, 'wb') as f:
            f.write(serialized)

        runtime = trt.Runtime(logger)
        self._trt_engine = runtime.deserialize_cuda_engine(serialized)
        self._trt_context = self._trt_engine.create_execution_context()
        self._trt_ready = True

        # Verify accuracy
        dummy = torch.randn(1, 3, 384, 384, device=self.device, dtype=torch.float16)
        with torch.inference_mode():
            ref_out = self.model.crop_model.get_features(dummy)
        trt_out = self._run_trt_backbone(dummy)
        max_diff = (ref_out.float() - trt_out.float()).abs().max().item()
        print(f"[TRT] {prec.upper()} engine built and cached (max diff: {max_diff:.4f})")
        print(f"[TRT] Cached to {cache_path}")

    def _run_trt_backbone(self, crops_fp16):
        """Run the TRT backbone engine on a batch of crop tensors.

        Reuses the execution context and output buffer across calls for speed.
        """
        batch = crops_fp16.shape[0]
        ctx = self._trt_context

        # Re-bind shapes only when batch size changes
        if batch != self._trt_last_batch:
            ctx.set_input_shape('input', tuple(crops_fp16.shape))
            output_shape = tuple(ctx.get_tensor_shape('output'))
            self._trt_output_buf = torch.empty(
                output_shape, dtype=torch.float16, device=self.device
            )
            self._trt_last_batch = batch

        ctx.set_tensor_address('input', crops_fp16.data_ptr())
        ctx.set_tensor_address('output', self._trt_output_buf.data_ptr())

        stream = torch.cuda.current_stream(self.device).cuda_stream
        ctx.execute_async_v3(stream)
        torch.cuda.synchronize()

        return self._trt_output_buf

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
        """Predict SMPL parameters."""
        if self._trt_ready:
            return self._predict_trt(frame_batch)
        return super().predict(frame_batch)

    def _predict_trt(self, frame_batch):
        """Hybrid pipeline: TRT backbone + reduced SMPL iterations."""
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

            # 5. TRT backbone features (dynamic batch, supports up to 24 people)
            features = self._run_trt_backbone(crops_flat.half())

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

            # 8. SMPL fitting (n_iter=1 instead of 3)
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
            'boxes': boxes[0],
        }

    def warmup(self, input_shape=(1024, 1024, 3)):
        """Warmup the model. Populates lazy weights and warms up GPU kernels."""
        if not self._warmed_up:
            mode = f"TRT {self._precision.upper()}" if self._trt_ready else "baseline"
            print(f"[NLF] Warming up ({mode} mode)...")
            self._ensure_weights_initialized(input_shape)
            dummy = np.zeros(input_shape, dtype=np.float32)
            with torch.no_grad():
                _ = self.predict_single_image(dummy)
            self._warmed_up = True
            print(f"[NLF] Warmup complete ({mode} mode)")
