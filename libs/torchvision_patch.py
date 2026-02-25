"""
Monkey-patch torchvision.ops to use custom NMS implementation for TorchScript compatibility.
This must be imported before loading any TorchScript models that use torchvision::nms.
"""

import torch
import torchvision.ops
from typing import List


def custom_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """
    Custom NMS implementation that works with TorchScript.
    This is a non-scripted version that replaces torchvision.ops.nms.
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    # Convert to CPU for stable sorting if needed
    device = boxes.device
    boxes_cpu = boxes.cpu()
    scores_cpu = scores.cpu()

    # Sort boxes by score (descending)
    sorted_indices = torch.argsort(scores_cpu, descending=True)
    boxes_sorted = boxes_cpu[sorted_indices]

    # Calculate areas
    x1 = boxes_sorted[:, 0]
    y1 = boxes_sorted[:, 1]
    x2 = boxes_sorted[:, 2]
    y2 = boxes_sorted[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    keep = []
    order = torch.arange(len(boxes_sorted))

    while order.numel() > 0:
        # Take the first (highest scoring) box
        i = order[0]
        keep.append(sorted_indices[i].item())

        if order.numel() == 1:
            break

        # Calculate IoU with remaining boxes
        remaining_indices = order[1:]

        # Intersection coordinates
        xx1 = torch.maximum(x1[i], x1[remaining_indices])
        yy1 = torch.maximum(y1[i], y1[remaining_indices])
        xx2 = torch.minimum(x2[i], x2[remaining_indices])
        yy2 = torch.minimum(y2[i], y2[remaining_indices])

        # Intersection area
        w = torch.clamp(xx2 - xx1, min=0)
        h = torch.clamp(yy2 - yy1, min=0)
        inter = w * h

        # IoU
        union = areas[i] + areas[remaining_indices] - inter
        iou = inter / (union + 1e-8)  # Add small epsilon to avoid division by zero

        # Keep boxes with IoU less than threshold
        mask = iou <= iou_threshold
        order = remaining_indices[mask]

    return torch.tensor(keep, dtype=torch.long, device=device)


def custom_batched_nms(boxes: torch.Tensor, scores: torch.Tensor, idxs: torch.Tensor,
                       iou_threshold: float) -> torch.Tensor:
    """
    Custom batched NMS implementation.
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    # Get the maximum batch index
    max_coordinate = boxes.max()

    # Offset boxes by batch index to prevent cross-batch suppression
    offsets = idxs.to(boxes.dtype) * (max_coordinate + 1)
    boxes_for_nms = boxes + offsets[:, None]

    # Perform NMS
    keep = custom_nms(boxes_for_nms, scores, iou_threshold)

    return keep


def patch_torchvision():
    """
    Monkey-patch torchvision.ops with custom NMS implementations.
    This allows TorchScript models to load even if they reference torchvision::nms.
    """
    # Save original functions in case we need them
    if not hasattr(torchvision.ops, '_original_nms'):
        torchvision.ops._original_nms = getattr(torchvision.ops, 'nms', None)
        torchvision.ops._original_batched_nms = getattr(torchvision.ops, 'batched_nms', None)

    # Replace with custom implementations
    torchvision.ops.nms = custom_nms
    torchvision.ops.batched_nms = custom_batched_nms

    # Also try to register as torch ops
    try:
        # Register the custom ops
        torch.ops.torchvision = torch.ops.torchvision if hasattr(torch.ops, 'torchvision') else type('torchvision', (), {})()
        torch.ops.torchvision.nms = custom_nms
        torch.ops.torchvision.batched_nms = custom_batched_nms
        print("Successfully patched torchvision NMS operations")
    except Exception as e:
        print(f"Note: Could not fully register torch ops: {e}")
        print("torchvision.ops functions have been patched successfully")


# Automatically patch when this module is imported
patch_torchvision()
