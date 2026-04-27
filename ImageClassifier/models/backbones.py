from config import freeze_vision, freeze_text, freeze_projection, freeze_cross_attn, freeze_logit_scale
from config import CACHE_PATH, my_image_encoder_name, my_text_encoder_name
from torch import nn
import torchvision.models as models
import timm
from transformers import BlipForImageTextRetrieval
from transformers import CLIPModel
from transformers import BertTokenizer, BertForMaskedLM


# 交叉注意力模块
class CrossAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ln = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

    def forward(self, q, kv):
        attn_out, _ = self.attn(q, kv, kv)
        out = self.ln(q + attn_out)
        out = self.ln(out + self.ffn(out))
        return out


class resnet34_classifier(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()

        self.model = models.resnet34(pretrained=pretrained)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)
        self.forward = self._forward_else

    def _forward_else(self, pixel_values):
        return self.model(pixel_values)


class shufflenet_v2_classifier(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        self.model = models.shufflenet_v2_x1_0(pretrained=pretrained)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)
        self.forward = self.forward_else


class vit_classifier(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        # from timm
        self.model = timm.create_model("vit_base_patch16_224", pretrained=pretrained, num_classes=num_classes)
        self.forward = self.forward_else


class blip_multimodal_classifier(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()

        self.image_encoder_name = my_image_encoder_name  # 通过config.py指定
        self.text_encoder_name = my_text_encoder_name

        # 选择文本编码器
        if self.text_encoder_name == "blip":
            blip, loading_info = BlipForImageTextRetrieval.from_pretrained("Salesforce/blip-itm-base-coco",
                                                                           cache_dir=CACHE_PATH,
                                                                           output_loading_info=True)
            self.text_encoder = blip.text_encoder

            # 检查是否是随机初始化的
            all_model_keys = set([name for name, _ in blip.named_parameters()])  # 模型全部参数名
            missing_keys = set(loading_info['missing_keys'])  # checkpoint 没有提供的权重（随机初始化）

        elif self.text_encoder_name == "bert":
            bert, loading_info = BertForMaskedLM.from_pretrained("bert-base-uncased", cache_dir=CACHE_PATH,
                                                                 output_loading_info=True)
            self.text_encoder = bert.bert

            all_model_keys = set([name for name, _ in bert.named_parameters()])
            missing_keys = set(loading_info['missing_keys'])

        else:
            raise ValueError(f"Unsupported text_decoder for blip_multimodal: {self.text_encoder_name}")

        # 近似成功加载的权重
        loaded_keys = all_model_keys - missing_keys
        print(f"Information form textencoder : 成功加载 {len(loaded_keys)} 个权重  随机初始化 {len(missing_keys)} 个权重")

        # 冻结文本编码器
        if freeze_text:
            # 冻结 BLIP 的 text encoder 大部分参数
            for name, param in self.text_encoder.named_parameters():
                # 只冻结大部分参数，保留 projection/head 层可训练（如果你想完全冻结改逻辑）
                param.requires_grad = False

        # 选择图像编码器并按结构冻结：clip 或 swin（可以扩展到）
        if self.image_encoder_name == "clip":
            self.img_enc = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", cache_dir=CACHE_PATH)

            # 冻结
            if freeze_vision:
                for param in self.img_enc.vision_model.parameters():
                    param.requires_grad = False

            # 试图推断图像编码器输出维度（常见属性）
            try:
                img_feat_dim = self.img_enc.vision_model.config.hidden_size
            except Exception:
                # 原来CLIP流程里用512，若遇到异常回退到512
                img_feat_dim = 512

        elif self.image_encoder_name == "swin":
            # 使用 timm 的 swin（注意：timm 的输出维度可能是 model.num_features 或 model.head.in_features）
            swin_name = "swin_base_patch4_window7_224"
            self.img_enc = timm.create_model(swin_name, pretrained=pretrained, num_classes=0, global_pool='avg')
            # num_classes=0 -> 不带分类头，输出特征

            # 冻结
            if freeze_vision:
                for param in self.img_enc.parameters():
                    param.requires_grad = False
            # 尝试读取常见属性
            try:
                img_feat_dim = getattr(self.img_enc, "num_features", None) or getattr(self.img_enc, "head",
                                                                                      None).in_features
            except Exception:
                img_feat_dim = 1024  # Swin-base 常见为 1024,回退值

        else:
            raise ValueError(f"Unsupported image_encoder for current model: {self.image_encoder_name}")

        # 投影层：把两路特征都映射到统一的768维
        proj_dim = 768  # 统一维度
        # 文本侧: BLIP text 输出通常 768，但我们仍然做 projection(健壮)
        self.txt_proj = nn.Sequential(
            nn.Linear(self._infer_blip_text_dim(), proj_dim),
            nn.LayerNorm(proj_dim),
            nn.Dropout(0.1)
        )
        # 图像侧:
        self.img_proj = nn.Sequential(
            nn.Linear(img_feat_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.Dropout(0.1)
        )

        # 交叉注意力(图片作 Query，文本作KV)
        self.cross_attn = CrossAttentionBlock(embed_dim=proj_dim, num_heads=8)

        # 分类头：先平均池化后接两层 MLP
        self.classifier = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(proj_dim // 2, num_classes)
        )

        # 仅训练 proj + classifier（其他部分默认已在上面冻结）
        # NOTE: 训练流程中若需解冻主干，调用 model.img_enc.train(); 解冻特定层可用 requires_grad = True

        # 绑定 forward
        self.forward = self._forward_blip_multimodal

        # 冻结文本编码器
        if freeze_text:
            # 冻结 BLIP 的 text encoder 大部分参数
            for name, param in self.text_encoder.named_parameters():
                # for name, param in self.blip_text_encoder.named_parameters():
                # 只冻结大部分参数，保留 projection/head 层可训练（如果你想完全冻结改逻辑）
                param.requires_grad = False

    # 尝试获取dim
    def _infer_blip_text_dim(self):
        # BLIP model 的 text encoder hidden size 常见为 768；尽量尝试读取 config
        try:
            return self.blip.config.text_config.hidden_size
        except Exception:
            return 768

    def _forward_blip_multimodal(self, pixel_values=None, input_ids=None, attention_mask=None):
        """
        Forward for BLIP multimodal wrapper.
        pixel_values: [B, 3, H, W]
        input_ids, attention_mask: text token ids & mask
        """

        # 文本特征
        txt_feats = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        ).last_hidden_state  # [B, T, txt_dim]

        # 投影到统一维度
        txt_proj = self.txt_proj(txt_feats)  # [B, T, proj_dim]

        # 图像特征
        if self.image_encoder_name == "clip":
            img_outputs = self.img_enc.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True
            )
            # 去掉 CLS token
            img_feats = img_outputs.last_hidden_state[:, 1:, :]  # [B, P, D_img]

        elif self.image_encoder_name == "swin":
            # Swin 输出 [B, H, W, C]
            img_feats = self.img_enc.forward_features(pixel_values)  # [B, H, W, C]
            B, H, W, C = img_feats.shape

            # 展平成多 token [B, H*W, C]，类似 CLIP 的 patch tokens
            img_feats = img_feats.view(B, H * W, C)  # [B, P, D_img], P=H*W
        else:
            raise ValueError("Unsupported image_backbone in forward_blip_multimodal")

        # 投影到统一维度
        img_proj = self.img_proj(img_feats)  # [B, P, proj_dim] or [B, 1, proj_dim]

        # cross-attention
        # Query = img, Key/Value = text
        fused = self.cross_attn(img_proj, txt_proj)  # [B, P, proj_dim]
        pooled = fused.mean(dim=1)  # [B, proj_dim]

        # 分类头
        logits = self.classifier(pooled)  # [B, num_classes]
        return logits
