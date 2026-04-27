import torch.nn as nn
from models.backbones import resnet34_classifier, blip_multimodal_classifier


# 对外部暴露统一的调用方式
class ImageClassifierWrapper(nn.Module):
    def __init__(self, backbone, num_classes, pretrained=True):
        super().__init__()
        if backbone in ["resnet34", "blip_multimodal"]:
            self.model = build_model(backbone, num_classes, pretrained)
        else:
            self.model = build_model(backbone, num_classes, pretrained)

    def forward(self, **kwargs):
        return self.model(**kwargs)


# 返回模型实例
def build_model(backbone, num_classes, pretrained):
    if backbone == "resnet34":
        model = resnet34_classifier(num_classes=num_classes, pretrained=pretrained)

    elif backbone == "unnamed":
        model = blip_multimodal_classifier(num_classes=num_classes, pretrained=pretrained)

    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    return model
