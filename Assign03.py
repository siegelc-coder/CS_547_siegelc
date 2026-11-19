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

if __name__ == "__main__":
    print("Assign03.py")
    print("Blood Cell Detection")

    # python Test_Assign03_Grad.py
    # python Eval_Assign03_Grad.py