from transformers import BlipModel
from transformers import AutoModel
import torch

CACHE_PATH = r"D:/Program/py/CLIP/cache"
import os

os.environ["TORCH_HOME"] = CACHE_PATH
os.environ["TRANSFORMERS_CACHE"] = CACHE_PATH
os.environ["HF_HOME"] = CACHE_PATH

model = AutoModel.from_pretrained("Salesforce/blip-itm-base-coco", cache_dir=CACHE_PATH)

# 查看权重 key
for k in model.state_dict().keys():
    print(k)
