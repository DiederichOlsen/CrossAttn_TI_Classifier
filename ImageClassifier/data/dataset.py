from torch.utils.data import Dataset
import os
from PIL import Image


# dataset
class HierarchicalImageTextDataset(Dataset):
    def __init__(self, root_dir):
        """
        root_dir: 数据集根目录，结构为：
        - root_dir/class1/img/*.jpg
        - root_dir/class1/txt/*.txt
        - root_dir/class2/img/*.jpg
        - ...
        """
        self.root_dir = root_dir
        self.label2id = {}
        self.samples = self._collect_samples()

    def _collect_samples(self):
        samples = []
        label_names = sorted(os.listdir(self.root_dir))

        for label_id, label_name in enumerate(label_names):
            label_path = os.path.join(self.root_dir, label_name)
            img_dir = os.path.join(label_path, "img")
            txt_dir = os.path.join(label_path, "text")

            if not (os.path.isdir(img_dir) and os.path.isdir(txt_dir)):
                continue  # 忽略不规范子目录

            # 记录 label → id 映射
            self.label2id[label_name] = label_id

            img_files = {f.split('.')[0]: os.path.join(img_dir, f)
                         for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))}
            txt_files = {f.split('.')[0]: os.path.join(txt_dir, f)
                         for f in os.listdir(txt_dir) if f.endswith('.txt')}

            common_keys = set(img_files.keys()) & set(txt_files.keys())

            for k in common_keys:
                samples.append((img_files[k], txt_files[k], label_id))

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, text_path, label = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        with open(text_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        return {"image": image, "text": text, "label": label}
