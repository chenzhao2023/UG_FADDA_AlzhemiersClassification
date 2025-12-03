import torch


def log_message(message):
    with open(cfg.LOG_SAVE_PATH, 'a') as log_file:
        log_file.write(message + "\n")
    print(message, flush=True)


class Config:
    # 📁 数据路径（每个目录下需包含 AD、NC、MCI 子文件夹，内含 ROI 数据）

    # 目标域ADNI
    SRC1_ROOT = "/dataset/AIBL"
    SRC2_ROOT = "/dataset/OASIS"
    TGT_ROOT = "/dataset/ADNI"

    # 目标域AIBL
    # SRC1_ROOT = "/dataset/ADNI"
    # SRC2_ROOT = "/dataset/OASIS"
    # TGT_ROOT = "/dataset/AIBL"
    # 目标域OASIS
    # SRC1_ROOT = "/dataset/ADNI"
    # SRC2_ROOT = "/dataset/AIBL"
    # TGT_ROOT = "/dataset/OASIS"

    # 📁 模型与结果保存目录
    SAVE_DIR = "./checkpoints"
    LOG_DIR = "./results"
    LOG_SAVE_PATH = "./log"
    # ⚙️ 模型参数
    NUM_CLASSES = 2
    DROPOUT_P = 0.1

    # ⚙️ 训练参数
    BATCH_SIZE = 32
    LR = 1e-3
    WEIGHT_DECAY = 1e-5
    DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    # 📌 阶段 1（风格对齐）
    EPOCHS_WARMUP = 25

    # 📌 阶段 2（分类训练）
    EPOCHS_TOTAL = 100

    # 🔗 损失权重
    LAMBDA_UCE = 0.5
    LAMBDA_CONSISTENCY = 0.5
    LAMBDA_KL = 0.1
    GAMMA = 5
    TAU_FEAT = 0.6



cfg = Config()


