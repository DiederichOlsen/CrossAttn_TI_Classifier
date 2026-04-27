import argparse

# cache_path = r"/public/home/diederich/temp/cache"
CACHE_PATH = r"D:/Program/py/CLIP/cache"
WEIGHT_PATH = r"D:/Program/py/ImageClassifier/weight"

# 冻结相关
freeze_vision = True  # 冻结视觉编码器
freeze_text = True  # 冻结文本编码器
freeze_projection = False  # 冻结投影层 (visual_projection / text_projection)
freeze_logit_scale = True  # 冻结 logit_scale (对分类任务没用)
freeze_cross_attn = False  # 是否冻结融合层

# 训练相关
parser = argparse.ArgumentParser()
parser.add_argument("--backbone", type=str, default="unnamed",
                    choices=["resnet34", "densenet121", "shufflenet_v2", "vit", "swin", "clip", "clip_img",
                             "unnamed"],
                    help="choose backbone")

parser.add_argument("--image_encoder", type=str, default="clip", choices=["clip", "swin"],
                    help="when using blip_multimodal backbone, which image encoder to use (clip or swin)")

parser.add_argument("--text_encoder", type=str, default="bert", choices=["blip", "bert"],
                    help="when using blip_multimodal backbone, which text encoder to use (blip or bert)")

# 训练超参数
parser.add_argument("--epochs", type=int, default=2, help="number of training epochs")
parser.add_argument("--batch_size", type=int, default=64, help="batch size for DataLoader")
parser.add_argument("--learning_rate", type=float, default=1e-4, help="learning rate for optimizer")
parser.add_argument("--weight_decay", type=float, default=0.01, help="weight decay for optimizer")

# 数据集及划分
parser.add_argument("--train_dir", type=str, default=r"D:/temp/nsfw_data2", required=False, help="path to train folder")
parser.add_argument("--val_dir", type=str, default=None,  help="path to val folder")
parser.add_argument("--test_dir", type=str, default=None,  help="path to test folder")

parser.add_argument("--test_size", type=float, default=0.2, help="proportion of test set")
parser.add_argument("--val_size", type=float, default=0.1, help="proportion of validation set from train_val")
parser.add_argument("--random_state", type=int, default=42, help="random seed for reproducibility")

# 早停
parser.add_argument("--patience", type=int, default=10, help="early stopping patience")
parser.add_argument("--use_early_stop", action="store_true", help="whether to use early stopping")

# 仅测试不训练
parser.add_argument("--test_only", action="store_true", help="whether to train")

args = parser.parse_args()

my_epochs = args.epochs
my_batch_size = args.batch_size
my_learning_rate = args.learning_rate
my_weight_decay = args.weight_decay

my_train_dir = args.train_dir
my_val_dir = args.val_dir
my_test_dir = args.test_dir

my_test_size = args.test_size
my_val_size = args.val_size
my_random_state = args.random_state
patience = args.patience
my_backbone_name = args.backbone
my_image_encoder_name = args.image_encoder
my_text_encoder_name = args.text_encoder
use_early_stop = args.use_early_stop
test_only = args.test_only


# 拼接存储文件名
early_stop_tag = "_early_stop" if use_early_stop else ""
text_encoder_tag = "_" + my_text_encoder_name  if my_text_encoder_name else ""
image_encoder_tag = "&" + my_image_encoder_name if my_image_encoder_name else ""

if my_backbone_name != "unnamed":
    save_path = WEIGHT_PATH + r"/" + my_backbone_name + early_stop_tag + r"_best_model.pt"
else:
    save_path = WEIGHT_PATH + r"/" + my_backbone_name + early_stop_tag + text_encoder_tag + image_encoder_tag +r"_best_model.pt"