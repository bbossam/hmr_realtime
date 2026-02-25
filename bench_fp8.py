"""Benchmark NLF at FP16 / FP8 / FP4 backbone precision.

Usage:
    python bench_fp8.py                    # webcam input
    python bench_fp8.py --image path.png   # single image
    python bench_fp8.py --precision fp8    # specific precision only
"""

import argparse
import time
import cv2
import numpy as np
import torch
import yaml

def get_frame(args):
    """Get a test frame from webcam or image file."""
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Cannot read image: {args.image}")
        return frame

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Cannot open webcam")
    return frame


def bench_detector(detector, frame_tensors, name):
    """Benchmark a detector on a list of frame tensors."""
    N = len(frame_tensors)

    # Warmup
    for _ in range(5):
        with torch.no_grad():
            detector.predict(frame_tensors[0])
    torch.cuda.synchronize()

    # Benchmark
    times = []
    people = []
    for i in range(N):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            r = detector.predict(frame_tensors[i % len(frame_tensors)])
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        people.append(0 if r is None else r['global_orient'].shape[0])

    times = np.array(times[5:])
    avg_ppl = np.mean(people[5:])
    print(f"  {name:<35} {np.median(times):7.1f}ms  {1000/np.median(times):6.1f} FPS  {avg_ppl:.0f} ppl")
    return np.median(times)


def main():
    parser = argparse.ArgumentParser(description="NLF FP8/FP4 backbone benchmark")
    parser.add_argument('--image', type=str, default=None, help='Path to test image')
    parser.add_argument('--config', type=str, default='config/config.yaml', help='Config path')
    parser.add_argument('--precision', type=str, default=None,
                        choices=['fp16', 'fp8', 'fp4', 'all'],
                        help='Precision to test (default: all)')
    parser.add_argument('--n-frames', type=int, default=60, help='Number of benchmark frames')
    args = parser.parse_args()

    device = torch.device('cuda')

    with open(args.config, 'r') as f:
        params = yaml.safe_load(f)

    config = params['SMPL_DEMO']

    # Get test frame
    frame = get_frame(args)
    h, w = frame.shape[:2]
    print(f"Input: {w}x{h}")

    # Create multiple frame tensors for benchmarking
    frame_tensors = []
    if args.image:
        img_t = torch.FloatTensor(frame.transpose(2, 0, 1)).unsqueeze(0).to(device)
        frame_tensors = [img_t] * args.n_frames
    else:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        for _ in range(args.n_frames):
            ret, f = cap.read()
            if ret:
                frame_tensors.append(
                    torch.FloatTensor(f.transpose(2, 0, 1)).unsqueeze(0).to(device)
                )
        cap.release()
        if not frame_tensors:
            frame_tensors = [torch.FloatTensor(frame.transpose(2, 0, 1)).unsqueeze(0).to(device)]
    print(f"Frames: {len(frame_tensors)}")

    precisions = ['fp16', 'fp8', 'fp4'] if args.precision in (None, 'all') else [args.precision]

    print(f"\n{'='*80}")
    print(f"  {'Mode':<35} {'Median':>8}  {'FPS':>8}  {'Ppl':>5}")
    print(f"  {'-'*70}")

    # 1. Baseline
    from libs.hmr import NLF
    baseline = NLF(config)
    baseline.eval()
    baseline.warmup(frame.shape)
    t_base = bench_detector(baseline, frame_tensors, "Baseline (detect_smpl_batched)")
    del baseline
    torch.cuda.empty_cache()

    # 2. Optimized (no TRT)
    from libs.hmr_optimized import NLFOptimized
    optimized = NLFOptimized(config)
    optimized.eval()
    optimized.warmup(frame.shape)
    bench_detector(optimized, frame_tensors, "Optimized (n_iter=1, no TRT)")
    del optimized
    torch.cuda.empty_cache()

    # 3. TensorRT at each precision
    from libs.hmr_tensorrt import NLFTensorRT
    for prec in precisions:
        try:
            det = NLFTensorRT(config, precision=prec)
            det.eval()
            det.warmup(frame.shape)
            t = bench_detector(det, frame_tensors, f"TensorRT {prec.upper()} (dynbatch + n_iter=1)")
            del det
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  TensorRT {prec.upper():<30} FAILED: {e}")

    print(f"{'='*80}")


if __name__ == '__main__':
    main()
