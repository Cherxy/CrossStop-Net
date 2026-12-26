import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

# =========================================================
# Paths
# =========================================================
datasets_root = os.environ.get('COD_DATA_ROOT', os.path.join(PARENT_DIR, 'Datasets'))
train_root = [os.path.join(datasets_root, 'COD-TrainDataset')]
test_root = os.path.join(datasets_root, 'COD-TestDataset')
val_root = os.path.join(test_root, 'CAMO')
SPLIT_COUNTS = {'CAMO': 250, 'CHAMELEON': 76, 'COD10K': 2026, 'NC4K': 4121}

local_eva02_weight_path = os.environ.get(
    'EVA02_WEIGHTS', os.path.join(BASE_DIR, 'checkpoints', 'eva02_large_patch14_448.safetensors')
)
PAPER_WEIGHTS = os.path.join(BASE_DIR, 'weights', 'crossstop-518-e50.safetensors')

# =========================================================
# Model setting
# =========================================================
MODEL_TYPE = 'large'   # small / base / large
TUNE_MODE = 'adapter'  # freeze / adapter / lora / full

# =========================================================
# Backbone stage partition
# Split EVA02 uniformly into 4 semantic stages.
# One stage feature is exported from each stage.
# =========================================================
NUM_BACKBONE_STAGES = 4

# =========================================================
# Adapter setting
# Serial adapter after every EVA02 transformer block.
# Only 4 stage-shared adapters are used: one adapter per semantic stage,
# but each adapter is still inserted serially after every block in that stage.
# =========================================================
ADAPTER_BOTTLENECK = 32
ADAPTER_DW_KERNEL = 3
ADAPTER_DROPOUT = 0.0
ADAPTER_WEIGHT_STD = 1e-3
ADAPTER_MIN_DIM = 32
ADAPTER_BLOCK_SCALE_INIT = 1.0
REPORT_PRETRAIN_LOADING = True

# =========================================================
# LoRA setting
# Only used when TUNE_MODE == 'lora'.
# =========================================================
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
LORA_TARGETS = ('qkv', 'proj')

# =========================================================
# Decoder
# Four projected feature maps at the same resolution are concatenated and fused.
# =========================================================
DECODER_DIM = 256
DECODER_NUM_HEADS = 6
DECODER_DROPOUT = 0.0

# =========================================================
# Data
# =========================================================
SCALE = 518
KEEP_RATIO = False
PAD_VALUE = 0
MASK_PAD_VALUE = 0

# =========================================================
# Training
# All non-encoder parameters start together, cosine decay to 5%.
EPOCHS = 50
WARMUP_EPOCHS = 0
SEED = 42
BATCH_SIZE = 16
NUM_WORKERS_TRAIN = 4
NUM_WORKERS_VAL = 4
LR = 1e-4
WEIGHT_DECAY = 5e-4
CLIP_GRAD = 0.5
AMP = True
DROP_PATH_RATE = 0.0
SAVE_LAST_CHECKPOINT = True

# =========================================================
# Inference
# =========================================================
TEST_DATASETS = ['CAMO', 'CHAMELEON', 'COD10K', 'NC4K']
TEST_FLIP = False
TEST_SCALES = [1.0]

# =========================================================
# Outputs
# =========================================================
METHOD_NAME = 'CrossStop-EVAonly'
EXP_NAME = f'{METHOD_NAME}_{MODEL_TYPE}_{TUNE_MODE}_{SCALE}_s{SEED}'
CKPT_PATH = os.path.join(BASE_DIR, 'runs', EXP_NAME)
LOG_PATH = os.path.join(CKPT_PATH, 'log')
RESULTS_ROOT = os.path.join(BASE_DIR, 'results', 'COD')
EVAL_ROOT = os.path.join(BASE_DIR, 'eval', EXP_NAME)

INITIALIZATION = 'EVA02-Large-only'
ACCUMULATE = 1
AUX = (0.1, 0.1, 0.05)
MARGIN = 0.5
