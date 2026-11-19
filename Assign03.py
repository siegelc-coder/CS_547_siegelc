"""
CS 547: Computer Vision and Image Processing
Assignment 03: Blood Cell Detection
Author: Christopher J. Siegel
"""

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

if __name__ == "__main__":
    print("Assign03.py")
    print("Blood Cell Detection")

    # python Test_Assign03_Grad.py
    # python Eval_Assign03_Grad.py