"""MediaPipe Pose (BlazePose) inside an enlarged box, mapped to the 17 COCO keypoints."""
import cv2
import numpy as np

# BlazePose landmark index of each COCO-17 keypoint
COCO_FROM_MEDIAPIPE = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
PAD = 1.25


def crop_box(img, bbox):
    x1, y1, x2, y2 = bbox
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * PAD, (y2 - y1) * PAD
    X1, Y1 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
    X2, Y2 = int(min(img.shape[1], cx + w / 2)), int(min(img.shape[0], cy + h / 2))
    return img[Y1:Y2, X1:X2], X1, Y1, (cx, cy)


def predict(pose, img_bgr, bbox_xyxy):
    """-> keypoints (17, 2) in image coordinates, scores (17,), detected (bool)."""
    crop, ox, oy, centre = crop_box(img_bgr, bbox_xyxy)
    res = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    if res.pose_landmarks is None:
        return np.tile(np.array(centre, float), (17, 1)), np.zeros(17), False
    lm = res.pose_landmarks.landmark
    h, w = crop.shape[:2]
    kp = np.array([[lm[i].x * w + ox, lm[i].y * h + oy] for i in COCO_FROM_MEDIAPIPE])
    sc = np.array([lm[i].visibility for i in COCO_FROM_MEDIAPIPE])
    return kp, sc, True
