from config import CACHE_PATH
from config import my_text_encoder_name
from torchvision import transforms
from transformers import CLIPProcessor, BlipProcessor, BertTokenizer
import torch

clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", cache_dir=CACHE_PATH, use_fast=True)
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base", cache_dir=CACHE_PATH, use_fast=True)
bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased", cache_dir=CACHE_PATH, use_fast=True)

cnn_transform = transforms.Compose([
    transforms.Resize((224, 224)),  # 和 CLIP 一样尺寸
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],  # CLIP mean
        std=[0.26862954, 0.26130258, 0.27577711]  # CLIP std
    )
])


# 将 Dataset返回的若干样本打包成一个batch

def collate_fn_clip_img_text(batch):
    images = [item['image'].convert("RGB") for item in batch]  # 强制转 RGB
    texts = [item['text'] for item in batch]
    labels = torch.tensor([item['label'] for item in batch])
    inputs = clip_processor(images=images, text=texts, return_tensors="pt", padding=True, truncation=True)
    inputs['labels'] = labels
    return inputs


def collate_fn_clip_img(batch):
    images = [item['image'].convert("RGB") for item in batch]  # 强制转 RGB
    labels = torch.tensor([item['label'] for item in batch])
    inputs = clip_processor(images=images, text=None, return_tensors="pt", padding=True, truncation=True)
    inputs['labels'] = labels
    return inputs


def collate_fn_blip_multimodal(batch):
    # 处理图像
    images = [item['image'].convert("RGB") for item in batch]
    image_inputs = clip_processor(images=images, return_tensors="pt")  # 只处理图像

    # 处理文本
    texts = [item['text'] for item in batch]
    if my_text_encoder_name == "blip":
        text_inputs = blip_processor(text=texts, return_tensors="pt", padding=True, truncation=True)
    elif my_text_encoder_name == "bert":
        text_inputs = bert_tokenizer(text=texts, return_tensors="pt", padding=True, truncation=True)
    else:
        raise ValueError(f"form collate_fn: Unsupported text_decoder : {my_text_encoder_name}")
    # 标签
    labels = torch.tensor([item['label'] for item in batch])

    # 合并成一个 dict
    batch_inputs = {
        'pixel_values': image_inputs['pixel_values'],  # CLIP 图像特征
        'input_ids': text_inputs['input_ids'],  # BLIP 文本 token
        'attention_mask': text_inputs['attention_mask'],
        'labels': labels
    }
    return batch_inputs


def collate_fn_else(batch):
    images = [item['image'].convert("RGB") for item in batch]
    # 使用cnn_transform处理
    pixel_values = torch.stack([cnn_transform(img) for img in images])
    labels = torch.tensor([item['label'] for item in batch])

    # 封装成统一的inputs dict
    inputs = {
        "pixel_values": pixel_values,
        "labels": labels
    }
    return inputs
