"""YOLOX-s infant detector (ONNX export; classes 0 infant, 1 bottle, 2 hand).

Pre-/post-processing: the RGB frame is resized to 640x640 without letterboxing, candidates need
objectness >= 0.4 and objectness x class score >= 0.4, then OpenCV NMS (IoU 0.5); boxes are scaled
back to the original resolution (integer pixels, x, y, w, h).
"""
import cv2
import numpy as np
import onnxruntime as ort

INPUT_SIZE = 640
CONF_THRESHOLD = 0.4
NMS_THRESHOLD = 0.5
INFANT_CLASS = 0


class InfantDetector:

    def __init__(self, onnx_path, use_cuda=True):
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.enable_cpu_mem_arena = False
        providers = ['CPUExecutionProvider']
        if use_cuda and 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.insert(0, 'CUDAExecutionProvider')
        self.session = ort.InferenceSession(onnx_path, sess_options=options, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def detect(self, frame_rgb):
        """All detections of one RGB frame after NMS, sorted by descending score.
        Each detection: dict(bbox=(x, y, w, h), score, class_id)."""
        h_orig, w_orig = frame_rgb.shape[:2]
        x = cv2.resize(frame_rgb, (INPUT_SIZE, INPUT_SIZE)).astype(np.float32)
        x = np.transpose(x, (2, 0, 1))[None]
        output = self.session.run(self.output_names, {self.input_name: x})[0][0]
        boxes, scores, class_ids = [], [], []
        for det in output:
            cx, cy, w, h, obj_conf = det[:5]
            if obj_conf < CONF_THRESHOLD:
                continue
            class_confs = det[5:]
            class_id = int(np.argmax(class_confs))
            score = obj_conf * class_confs[class_id]
            if score >= CONF_THRESHOLD:
                boxes.append([int(cx - w / 2), int(cy - h / 2), int(w), int(h)])
                scores.append(float(score))
                class_ids.append(class_id)
        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESHOLD, NMS_THRESHOLD)
        dets = []
        for idx in keep:
            if isinstance(idx, (list, tuple, np.ndarray)):
                idx = idx[0]
            bx, by, bw, bh = boxes[idx]
            dets.append(dict(bbox=(int(bx * w_orig / INPUT_SIZE), int(by * h_orig / INPUT_SIZE),
                                   int(bw * w_orig / INPUT_SIZE), int(bh * h_orig / INPUT_SIZE)),
                             score=scores[idx], class_id=class_ids[idx]))
        return sorted(dets, key=lambda d: d['score'], reverse=True)

    def best_infant(self, frame_rgb, top_k=None):
        """Highest-scoring infant detection, or None. With top_k, only the top_k detections of any class
        are considered (pseudo-label generation uses top_k=3)."""
        dets = self.detect(frame_rgb)
        if top_k is not None:
            dets = dets[:top_k]
        return next((d for d in dets if d['class_id'] == INFANT_CLASS), None)


def fallback_box(width, height):
    """Box used for video frames without an infant detection: full height, central 1/2.7 of the width."""
    w = width // 2.7
    return ((width - w) // 2, 0, w, height)
