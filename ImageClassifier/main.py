from config import use_early_stop, my_image_encoder_name, my_text_encoder_name, my_backbone_name, my_batch_size, \
    my_random_state
from config import my_epochs, my_learning_rate, my_weight_decay, my_test_size, my_val_size
from config import save_path
from config import CACHE_PATH
from config import test_only
from config import my_train_dir, my_val_dir, my_test_dir
from data.dataset import HierarchicalImageTextDataset
import torch
from torch.utils.data import DataLoader, Subset
from torch import nn
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from data.collate_fns import collate_fn_blip_multimodal, collate_fn_else
from models.wrapper import ImageClassifierWrapper
from train.trainer import train, evaluate, load_model
import os

os.environ["TORCH_HOME"] = CACHE_PATH
os.environ["TRANSFORMERS_CACHE"] = CACHE_PATH
os.environ["HF_HOME"] = CACHE_PATH

if __name__ == "__main__":
    print("CUDA available:", torch.cuda.is_available())
    print("Current device:", torch.cuda.current_device() if torch.cuda.is_available() else "CPU only")
    if use_early_stop:
        print("---using early stop strategy---")
    else:
        print("---not using early stop strategy---")

    if test_only:
        print("---test only---")

    print(f"current model: {my_backbone_name}")

    # 数据集路径
    # root_dir = r"D:/temp/nsfw_data2"
    # root_dir = r"/root/private_data/project/CLIP/data2"
    # root_dir = r"/root/private_data/temp/nsfw_coco"

    # 数据集划分
    base_train_dataset = HierarchicalImageTextDataset(my_train_dir)
    num_classes = len(base_train_dataset.label2id)
    print(f"---got {num_classes} classes!---")

    # 根据存在的目录决定划分方式
    if my_val_dir and my_test_dir:
        print("---got train_dir, val_dir, test_dir---")
        train_set = base_train_dataset
        val_set = HierarchicalImageTextDataset(my_val_dir)
        test_set = HierarchicalImageTextDataset(my_test_dir)

    elif my_val_dir:
        print("---got train_dir, val_dir---")
        train_test_idx = list(range(len(base_train_dataset)))
        train_idx, test_idx = train_test_split(train_test_idx, test_size=my_test_size, random_state=my_random_state)
        train_set = Subset(base_train_dataset, train_idx)
        val_set = HierarchicalImageTextDataset(my_val_dir)
        test_set = Subset(base_train_dataset, test_idx)

    elif my_test_dir:
        print("---got train_dir, test_dir---")
        train_val_idx = list(range(len(base_train_dataset)))
        train_idx, val_idx = train_test_split(train_val_idx, test_size=my_val_size, random_state=my_random_state)
        train_set = Subset(base_train_dataset, train_idx)
        val_set = Subset(base_train_dataset, val_idx)
        test_set = HierarchicalImageTextDataset(my_test_dir)

    else:
        print("---got train_dir---")
        train_val_test_dataset = HierarchicalImageTextDataset(my_train_dir)
        train_val_idx, test_idx = train_test_split(list(range(len(train_val_test_dataset))), test_size=my_test_size,
                                                   random_state=my_random_state)
        train_idx, val_idx = train_test_split(train_val_idx, test_size=my_val_size, random_state=my_random_state)
        train_set = Subset(train_val_test_dataset, train_idx)
        val_set = Subset(train_val_test_dataset, val_idx)
        test_set = Subset(train_val_test_dataset, test_idx)

    # # 分别平衡
    # train_dataset = balance_subset(train_dataset, dataset, class_ratio=1.0, random_state=my_random_state)
    # val_dataset = balance_subset(val_dataset, dataset, class_ratio=1.0, random_state=my_random_state)
    # test_dataset = balance_subset(test_dataset, dataset, class_ratio=1.0, random_state=my_random_state)

    # 设置对应collate_fn
    if my_backbone_name == "unnamed":
        my_collate_fn = collate_fn_blip_multimodal
    else:
        my_collate_fn = collate_fn_else

    # 创建DataLoader
    train_loader = DataLoader(train_set, batch_size=my_batch_size, shuffle=True, collate_fn=my_collate_fn)
    val_loader = DataLoader(val_set, batch_size=my_batch_size, shuffle=False, collate_fn=my_collate_fn)
    test_loader = DataLoader(test_set, batch_size=my_batch_size, shuffle=False, collate_fn=my_collate_fn)

    # dataloader = DataLoader(dataset, batch_size=my_batch_size, shuffle=True,
    #                         collate_fn=my_collate_fn)

    # train and test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not test_only:
        model = ImageClassifierWrapper(backbone=my_backbone_name, num_classes=num_classes).to(device)

        # optimizer and loss function
        optimizer = AdamW(model.parameters(), lr=my_learning_rate, weight_decay=my_weight_decay)
        criterion = nn.CrossEntropyLoss()

        # print params state
        # for name, param in model.named_parameters():
        #     print(f"{name}: requires_grad={param.requires_grad}")

        # train
        train(model, train_loader, val_loader, optimizer, criterion, device, epochs=my_epochs)

    # load and test
    model = ImageClassifierWrapper(backbone=my_backbone_name, num_classes=num_classes).to(device)
    model = load_model(model, save_path, device)

    # print(f"---test: backbone={my_backbone_name}  image_encoder={my_image_encoder_name}  text_encoder={
    # my_text_encoder_name}  early_stop={use_early_stop}---")

    # print result
    acc, precision, recall, f1 = evaluate(model, test_loader, device)

    LINE_WIDTH = 100  # 总宽度
    line_1 = f"   backbone={my_backbone_name:<15}         image_encoder={my_image_encoder_name:<15}"
    line_2 = f"   text_encoder={my_text_encoder_name:<15}     early_stop={str(use_early_stop):<15}"
    line_3 = f"   Accuracy: {acc:<8.4f}  Precision: {precision:<8.4f}  Recall: {recall:<8.4f}  F1-score: {f1:<8.4f}"
    line_4 = f"   current dataset: {my_train_dir}"
    pad_len_1 = LINE_WIDTH - len(line_1) - 2
    pad_len_2 = LINE_WIDTH - len(line_2) - 2
    pad_len_3 = LINE_WIDTH - len(line_3) - 2
    pad_len_4 = LINE_WIDTH - len(line_4) - 2

    print("|" + "-" * (LINE_WIDTH - 2) + "|")
    print(f"|{'FINAL RESULT':^{LINE_WIDTH - 2}}|")  # 居中标题
    print("|" + "-" * (LINE_WIDTH - 2) + "|")
    print("|" + line_1 + " " * pad_len_1 + "|")
    print("|" + line_2 + " " * pad_len_2 + "|")
    print("|" + line_4 + " " * pad_len_4 + "|")
    print("|" + "-" * (LINE_WIDTH - 2) + "|")
    print("|" + line_3 + " " * pad_len_3 + "|")
    print("|" + "-" * (LINE_WIDTH - 2) + "|")
