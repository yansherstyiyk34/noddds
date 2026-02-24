import numpy as np
import torch
import copy
import logging

logger = logging.getLogger(__name__)


# -----------------------------
# Utilities
# -----------------------------

def _get(meta, key):
    if isinstance(meta, dict):
        return meta.get(key, None)
    return getattr(meta, key, None)


def _set(meta, key, value):
    if isinstance(meta, dict):
        meta[key] = value
    else:
        setattr(meta, key, value)


def _ema(prev, curr, alpha, conf_thresh):
    if prev is None or curr is None:
        return curr
    if prev.shape != curr.shape:
        return curr

    result = curr.copy()

    for i in range(len(curr)):
        prev_conf = prev[i, 2] if prev.shape[1] > 2 else 1.0
        curr_conf = curr[i, 2] if curr.shape[1] > 2 else 1.0

        if prev_conf >= conf_thresh and curr_conf >= conf_thresh:
            result[i, :2] = alpha * curr[i, :2] + (1 - alpha) * prev[i, :2]

    return result


def _smooth_sequence(pose_metas, alpha, conf_body, conf_hand):
    smoothed = [copy.deepcopy(m) for m in pose_metas]

    prev_body = None
    prev_lhand = None
    prev_rhand = None

    for meta in smoothed:

        body = _get(meta, "keypoints_body")
        if body is not None:
            body = np.array(body, dtype=np.float32)
            body = _ema(prev_body, body, alpha, conf_body)
            _set(meta, "keypoints_body", body)
            prev_body = body

        lhand = _get(meta, "keypoints_lhand")
        if lhand is not None:
            lhand = np.array(lhand, dtype=np.float32)
            lhand = _ema(prev_lhand, lhand, alpha, conf_hand)
            _set(meta, "keypoints_lhand", lhand)
            prev_lhand = lhand

        rhand = _get(meta, "keypoints_rhand")
        if rhand is not None:
            rhand = np.array(rhand, dtype=np.float32)
            rhand = _ema(prev_rhand, rhand, alpha, conf_hand)
            _set(meta, "keypoints_rhand", rhand)
            prev_rhand = rhand

    return smoothed


def _render_simple(meta, width, height):
    import cv2

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    body = _get(meta, "keypoints_body")

    if body is None:
        return canvas

    body = np.array(body)

    for pt in body:
        x = int(pt[0] * width) if pt[0] <= 1 else int(pt[0])
        y = int(pt[1] * height) if pt[1] <= 1 else int(pt[1])
        conf = pt[2] if len(pt) > 2 else 1.0

        if conf > 0.1:
            cv2.circle(canvas, (x, y), 3, (0, 255, 0), -1)

    return canvas


# -----------------------------
# Node
# -----------------------------

class TSPoseDataSmoother:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pose_data": ("POSEDATA",),
                "smooth_alpha": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "conf_thresh_body": ("FLOAT", {
                    "default": 0.2,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "conf_thresh_hands": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "POSEDATA")
    RETURN_NAMES = ("IMAGE", "pose_data")
    FUNCTION = "smooth"
    CATEGORY = "WanAnimatePreprocess"

    def smooth(self, pose_data, smooth_alpha, conf_thresh_body, conf_thresh_hands):

        pose_metas = pose_data.get("pose_metas", None)

        if not pose_metas:
            logger.warning("No pose_metas found")
            empty = torch.zeros(1, 64, 64, 3)
            return (empty, pose_data)

        # Detect resolution from first meta
        first = pose_metas[0]
        width = _get(first, "width") or 512
        height = _get(first, "height") or 512

        smoothed = _smooth_sequence(
            pose_metas,
            smooth_alpha,
            conf_thresh_body,
            conf_thresh_hands
        )

        # Render preview images
        images = []

        for meta in smoothed:
            img = _render_simple(meta, width, height)
            images.append(img)

        images_np = np.stack(images, 0)
        images_tensor = torch.from_numpy(images_np).float() / 255.0

        new_pose_data = dict(pose_data)
        new_pose_data["pose_metas"] = smoothed

        return (images_tensor, new_pose_data)


NODE_CLASS_MAPPINGS = {
    "TSPoseDataSmoother": TSPoseDataSmoother,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TSPoseDataSmoother": "TS Pose Data Smoother (Wan2.2+)",
}