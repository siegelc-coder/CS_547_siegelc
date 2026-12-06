"""
CS 547: Computer Vision and Image Processing
Assignment 03: Blood Cell Detection
Author: Christopher J. Siegel
"""
import os
import json
import cv2
import numpy as np
from skimage.segmentation.slic_superpixels import slic

class CellFinder:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.model = None
        self.wbc_params = None
        self.rbc_params = None

        wbc_path = os.path.join(model_dir, "wbc_params.json")
        rbc_path = os.path.join(model_dir, "rbc_params.json")
        if os.path.exists(wbc_path):
            with open(wbc_path, "r") as stream:
                self.wbc_params = json.load(stream)
        if os.path.exists(rbc_path):
            with open(rbc_path, "r") as stream:
                self.rbc_params = json.load(stream)

    def train_WBC(self, train_data):
        self.wbc_params = self._train_size_parameters(train_data, 1.45)
        os.makedirs(self.model_dir, exist_ok=True)
        with open(os.path.join(self.model_dir, "wbc_params.json"), "w") as stream:
            json.dump(self.wbc_params, stream)

    def train_RBC(self, train_data):
        self.rbc_params = self._train_size_parameters(train_data, 1.12)
        os.makedirs(self.model_dir, exist_ok=True)
        with open(os.path.join(self.model_dir, "rbc_params.json"), "w") as stream:
            json.dump(self.rbc_params, stream)

    def _train_size_parameters(self, train_data, expansion):
        widths = []
        heights = []
        area_ratios = []
        counts = []

        for image, objects in train_data:
            boxes = objects["bbox"]
            counts.append(len(boxes))
            image_area = float(image.shape[0] * image.shape[1])
            for box in boxes:
                ymin, xmin, ymax, xmax = box
                width = float(max(1, xmax - xmin))
                height = float(max(1, ymax - ymin))
                widths.append(width)
                heights.append(height)
                area_ratios.append(width * height / image_area)

        def median(values, default):
            return float(np.median(values)) if values else default

        median_count = median(counts, 1.0)
        return {
            "median_width": median(widths, 100.0),
            "median_height": median(heights, 100.0),
            "median_area_ratio": median(area_ratios, 0.06),
            "median_count": median_count,
            "expansion": expansion,
        }
    
    def find_WBC(self, image):
        return self._find_by_color(image, "wbc")

    def find_RBC(self, image):
        return self._find_by_color(image, "rbc")

    def _superpixel_kmeans_mask(self, image, cluster_count, target_bgr):
        height, width = image.shape[:2]
        approximate_size = max(18, int(np.sqrt((height * width) / 700)))
        segments = slic(
            image,
            n_segments=max(40, int((height * width) / (approximate_size * approximate_size))),
            compactness=12,
            sigma=1,
            start_label=0,
            channel_axis=-1,
        )

        count = int(np.max(segments)) + 1
        means = np.zeros((count, 3), dtype=np.float32)
        for group in range(count):
            mask = np.where(segments == group, 255, 0).astype(np.uint8)
            means[group] = cv2.mean(image, mask=mask)[0:3]

        samples = means.reshape(-1, 1, 3).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.25)
        _, labels, centers = cv2.kmeans(
            samples,
            cluster_count,
            None,
            criteria,
            3,
            cv2.KMEANS_PP_CENTERS,
        )

        distance = np.linalg.norm(centers - np.asarray(target_bgr, dtype=np.float32), axis=1)
        selected = int(np.argmin(distance))
        selected_colors = np.where(labels.flatten() == selected, 255, 0).astype(np.uint8)
        mask = selected_colors[segments]
        return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)[:, :, 0]

    def _find_by_color(self, image, cell_kind):
        if image is None or image.size == 0:
            return []

        height, width = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        if cell_kind == "wbc":
            mask = self._superpixel_kmeans_mask(
                image, cluster_count=5, target_bgr=(255, 40, 40)
            )
            blue_hue = cv2.inRange(hsv, (100, 35, 20), (155, 255, 220))
            blue_hue = cv2.bitwise_or(mask, blue_hue)
            mask = cv2.morphologyEx(
                blue_hue,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            )
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            params = self.wbc_params or {
                "median_width": 100.0,
                "median_height": 100.0,
                "median_area_ratio": 0.06,
                "median_count": 1.0,
                "expansion": 1.45,
            }
            area_min = height * width * 0.004
            area_max = height * width * 0.28
            max_boxes = 3
        else:
            # RBCs are red/pink discs. Select red/pink pixels in HSV while
            # rejecting darker or nearly neutral background regions.
            lower_red_a = cv2.inRange(hsv, (0, 35, 35), (12, 255, 255))
            lower_red_b = cv2.inRange(hsv, (150, 35, 35), (179, 255, 255))
            mask = cv2.bitwise_or(lower_red_a, lower_red_b)
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            )
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            )
            params = self.rbc_params or {
                "median_width": 70.0,
                "median_height": 70.0,
                "median_area_ratio": 0.025,
                "median_count": 20.0,
                "expansion": 1.12,
            }
            area_min = height * width * 0.0008
            area_max = height * width * 0.08
            max_boxes = max(20, int(round(params["median_count"] * 1.5)))
        
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        boxes = []
        image_area = float(height * width)
        for index in range(1, count):
            x, y, component_width, component_height, area = stats[index]
            if area < area_min or area > area_max:
                continue
            aspect = component_width / max(component_height, 1)
            if aspect < 0.35 or aspect > 2.85:
                continue

            y1 = int(y)
            x1 = int(x)
            y2 = int(y + component_height)
            x2 = int(x + component_width)
            box_width = x2 - x1
            box_height = y2 - y1
            expansion = float(params["expansion"])
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            x1 = max(0, int(round(cx - box_width * expansion / 2.0)))
            x2 = min(width, int(round(cx + box_width * expansion / 2.0)))
            y1 = max(0, int(round(cy - box_height * expansion / 2.0)))
            y2 = min(height, int(round(cy + box_height * expansion / 2.0)))

            size_ratio = ((x2 - x1) * (y2 - y1)) / image_area
            boxes.append((y1, x1, y2, x2, size_ratio))

        boxes = self._nms(boxes, 0.25)
        boxes.sort(key=lambda box: box[4], reverse=True)

        if cell_kind == "wbc":
            result = boxes[:max_boxes]
        else:
            if len(boxes) > max_boxes:
                result = boxes[:max_boxes]
            else:
                result = boxes

        return [list(box[:4]) for box in result]
    
    def _nms(self, boxes, iou_threshold):
        if not boxes:
            return []
        kept = []
        remaining = list(boxes)
        while remaining:
            current = remaining.pop(0)
            kept.append(current)
            filtered = []
            for candidate in remaining:
                iou = self._box_iou(current[:4], candidate[:4])
                if iou < iou_threshold:
                    filtered.append(candidate)
            remaining = filtered
        return kept  
    
    @staticmethod
    def _box_iou(first, second):
        y1 = max(first[0], second[0])
        x1 = max(first[1], second[1])
        y2 = min(first[2], second[2])
        x2 = min(first[3], second[3])
        intersection = max(0, y2 - y1) * max(0, x2 - x1)
        area1 = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
        area2 = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0.0 
             
if __name__ == "__main__":
    print("Assign03.py")
    print("Blood Cell Detection")

    # python Test_Assign03_Grad.py
    # python Eval_Assign03_Grad.py