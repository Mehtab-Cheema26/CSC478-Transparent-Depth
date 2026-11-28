"""Save detector and per-box segmentation evidence without changing predictions."""
import json
from pathlib import Path

import cv2
import numpy as np
from maskio import mask_scores


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def pixels(path, mask):
    if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
        raise OSError(f"Could not write {path}")


def array(tensor):
    return tensor.cpu().numpy()


def outcome(box_count, foreground):
    if box_count == 0:
        if foreground:
            raise ValueError("Foreground without a retained detector box")
        return "no_retained_dino_boxes"
    return "boxes_but_no_sam_foreground" if foreground == 0 else "nonempty_prediction"


class MaskTrace:
    def __init__(self, folder, image):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.image = image
        self.detector = None
        self.sam_boxes = []

    def __call__(self, stage, payload):
        if stage == "detector":
            boxes = payload["boxes"]
            detections = payload["detections"]
            scores = array(detections["scores"]).tolist()
            if len(scores) != len(boxes):
                raise ValueError("Detector score/box count mismatch")
            labels = detections.get("text_labels")
            if labels is None:
                labels = detections.get("labels", [])
            if labels is None:
                labels = []
            if hasattr(labels, "cpu"):
                labels = labels.cpu().tolist()
            retained = [dict(index=i, xyxy=list(map(float, box)), score=float(scores[i]),
                             label=str(labels[i]) if len(labels) > i else None)
                        for i, box in enumerate(boxes)]
            self.detector = dict(retained_count=len(boxes), retained_boxes=retained)
            raw = getattr(payload["outputs"], "logits", None)
            if raw is not None:
                logits = array(raw)[0]
                # GroundingDinoContrastiveEmbedding intentionally fills masked
                # and padded text positions with -inf in Transformers 4.57.1.
                # Its sigmoid is exactly zero; NaN and +inf remain errors.
                if np.isnan(logits).any() or np.isposinf(logits).any():
                    raise ValueError("Nonfinite detector logits")
                maxima = logits.max(axis=-1)
                max_scores = 1 / (1 + np.exp(-np.clip(maxima, -80, 80)))
                max_scores[np.isneginf(maxima)] = 0
                self.detector["negative_infinity_token_logits"] = int(np.isneginf(logits).sum())
                self.detector["queries_without_finite_token_logits"] = int(np.isneginf(maxima).sum())
                order = np.argsort(-max_scores, kind="stable")[:10]
                candidates = getattr(payload["outputs"], "pred_boxes", None)
                candidates = array(candidates)[0] if candidates is not None else None
                self.detector["top_raw_queries"] = [dict(query=int(i), max_token_score=float(max_scores[i]),
                    normalized_center_xywh=candidates[i].tolist() if candidates is not None else None) for i in order]
                self.detector["raw_query_note"] = "Maximum token scores before postprocessing; not calibrated object probabilities or a threshold-tuning recommendation"
            write_json(self.folder / "detector.json", self.detector)
            drawing = cv2.cvtColor(np.asarray(self.image), cv2.COLOR_RGB2BGR)
            for item in retained:
                x0, y0, x1, y1 = map(round, item["xyxy"])
                cv2.rectangle(drawing, (x0, y0), (x1, y1), (0, 255, 255), 2)
                cv2.putText(drawing, f"{item['index']}: {item['score']:.3f}",
                            (max(0, x0), max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            if not retained:
                cv2.putText(drawing, "No retained DINO boxes", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
            if not cv2.imwrite(str(self.folder / "detector_boxes.jpg"), drawing):
                raise OSError("Could not save detector overlay")
        elif stage == "sam":
            count = len(payload["boxes"])
            masks = array(payload["masks"]).reshape(count, -1, self.image.height, self.image.width).any(axis=1)
            logits = array(payload["outputs"].pred_masks).reshape(count, -1)
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite SAM mask logits")
            quality = getattr(payload["outputs"], "iou_scores", None)
            quality = array(quality).reshape(count, -1).tolist() if quality is not None else [None] * count
            for i, mask in enumerate(masks):
                index = payload["box_offset"] + i
                filename = f"sam_box_{index:03d}.png"
                pixels(self.folder / filename, mask)
                self.sam_boxes.append(dict(box_index=index, mask_file=filename,
                    foreground_pixels=int(mask.sum()), logit_min=float(logits[i].min()),
                    logit_max=float(logits[i].max()), predicted_quality=quality[i]))
            write_json(self.folder / "sam_boxes.json", self.sam_boxes)
        else:
            raise ValueError(f"Unknown trace stage: {stage}")

    def finish(self, raw_mask, reference, saved_mask, radius):
        if self.detector is None or len(self.sam_boxes) != self.detector["retained_count"]:
            raise ValueError("Incomplete detector/SAM trace")
        pixels(self.folder / "sam_union.png", raw_mask)
        final = raw_mask.copy()
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            final = cv2.dilate(final.astype(np.uint8), kernel) > 0
        pixels(self.folder / "final_dilate3.png", final)
        if not self.sam_boxes:
            write_json(self.folder / "sam_boxes.json", [])
        rgb = cv2.cvtColor(np.asarray(self.image), cv2.COLOR_RGB2BGR)
        colour = np.zeros_like(rgb)
        colour[:, :, 2] = final.astype(np.uint8) * 255
        colour[:, :, 1] = reference.astype(np.uint8) * 255
        selected = final | reference
        rgb[selected] = cv2.addWeighted(rgb, .6, colour, .4, 0)[selected]
        if not cv2.imwrite(str(self.folder / "prediction_overlay.jpg"), rgb):
            raise OSError("Could not save prediction overlay")
        return dict(stage_outcome=outcome(self.detector["retained_count"], int(raw_mask.sum())),
                    detector_boxes=self.detector["retained_count"],
                    empty_sam_boxes=sum(row["foreground_pixels"] == 0 for row in self.sam_boxes),
                    raw_foreground_pixels=int(raw_mask.sum()), final_foreground_pixels=int(final.sum()),
                    saved_foreground_pixels=int(saved_mask.sum()), changed_pixels=int((final != saved_mask).sum()),
                    historical_mask_reproduced=bool(np.array_equal(final, saved_mask)),
                    **mask_scores(final, reference))
