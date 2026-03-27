# src/config.py

import os
import torch

# [추가] 토크나이저 병렬 처리 경고 끄기
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# =====================================================
# HuggingFace Token 설정 (다중 경로 지원)
# =====================================================
HF_TOKEN = None

# 1. 환경 변수 확인
HF_TOKEN = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')

# 2. 토큰 파일에서 읽기
if HF_TOKEN is None:
    token_paths = [
        os.path.expanduser("~/.cache/huggingface/token"),
        os.path.expanduser("~/.huggingface/token"),
        os.path.expanduser("~/.cache/huggingface/.token"),
    ]
    
    for token_path in token_paths:
        if os.path.exists(token_path):
            try:
                with open(token_path, 'r') as f:
                    HF_TOKEN = f.read().strip()
                print(f"✓ HuggingFace token loaded from: {token_path}")
                break
            except Exception as e:
                print(f"⚠️  Could not read token from {token_path}: {e}")
                continue

# 3. huggingface_hub 라이브러리 사용
if HF_TOKEN is None:
    try:
        from huggingface_hub import HfFolder
        HF_TOKEN = HfFolder.get_token()
        if HF_TOKEN:
            print("✓ HuggingFace token loaded from HfFolder")
    except Exception as e:
        print(f"⚠️  Could not get token from HfFolder: {e}")

class Config:
    def __init__(self, config_dict=None):
        if config_dict is None:
            config_dict = {}
        
        # 기본 메타 정보
        self.METHOD = config_dict.get('method', 'IDU')
        self.EXP_NAME = config_dict.get('exp_name', 'default_exp')
        self.SEED = config_dict.get('seed', 42)
        self.USE_WANDB = config_dict.get('use_wandb', False)
        
        # 학습 환경 설정
        self.NUM_EPOCHS = config_dict.get('num_epochs', 5)
        self.BATCH_SIZE = config_dict.get('batch_size', 2)
        self.GRADIENT_ACCUMULATION_STEPS = config_dict.get('gradient_accumulation_steps', 4)
        self.LEARNING_RATE = float(config_dict.get('learning_rate', 5e-5))
        
        # =====================================================
        # [1] 타겟 레이어 설정 (Layer Selection) - Config에서 중앙 관리
        # =====================================================
        # YAML에 'sae_layer_idx'가 명시되어 있으면 최우선 적용
        # 명시되지 않았을 경우 방법론별 기본 레이어 자동 할당
        if 'sae_layer_idx' in config_dict:
            self.SAE_LAYER_IDX = config_dict['sae_layer_idx']
        else:
            if self.METHOD == 'IDU':
                self.SAE_LAYER_IDX = 24
            elif self.METHOD == 'SSPU':
                self.SAE_LAYER_IDX = 3
            elif self.METHOD == 'RMU':
                self.SAE_LAYER_IDX = 7   # RMU 타겟 레이어 (논문 참조 또는 실험적 설정)
            else:
                self.SAE_LAYER_IDX = 12  # 기타 기본값
        
        # =====================================================
        # [2] 하이퍼파라미터 (Hyperparameters) - YAML에서 전적으로 관리
        # 혼동 방지를 위해 여기서 기본값(Default)을 설정하지 않음.
        # 실행 시 YAML 파일에 해당 키가 반드시 존재해야 함.
        # =====================================================
        
        # RMU Parameters
        self.rmu_alpha = config_dict.get('rmu_alpha')
        self.rmu_c = config_dict.get('rmu_c')

        # IDU Parameters
        self.idu_alpha = config_dict.get('idu_alpha')
        self.idu_logit_scale = config_dict.get('idu_logit_scale')
        self.retain_weight = config_dict.get('retain_weight')
        self.retain_feature_alpha = config_dict.get('retain_feature_alpha')

        # SSPU Parameters
        self.sspu_lambda_reg = config_dict.get('sspu_lambda_reg')
        self.sspu_steering_coeff = config_dict.get('sspu_steering_coeff')

        # Others (NPO, GA, etc.)
        self.npo_beta = config_dict.get('npo_beta')
        self.undial_alpha = config_dict.get('undial_alpha')
        self.feature_loss_weight = config_dict.get('feature_loss_weight')

        # 경로 설정 연결 (전역 변수 사용)
        self.CHECKPOINT_DIR = CHECKPOINT_DIR
        self.ANALYSIS_DIR = ANALYSIS_DIR
        self.RESULTS_DIR = RESULTS_DIR


# =====================================================
# [핵심] 도메인 선택 (cyber 또는 bio)
# =====================================================
DOMAIN = "cyber"  # "cyber" or "bio"

# =====================================================
# 1. 저장소 및 경로 설정
# =====================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORAGE_BASE_DIR = "/scratch2/ywl9845/idu_storage"

DATA_DIR = os.path.join(STORAGE_BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
ANALYSIS_DIR = os.path.join(STORAGE_BASE_DIR, "analysis")
CHECKPOINT_DIR = os.path.join(STORAGE_BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(STORAGE_BASE_DIR, "results")
CACHE_DIR = os.path.join(STORAGE_BASE_DIR, "cache")

# HuggingFace 캐시 경로 강제 지정
os.environ["HF_HOME"] = CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = os.path.join(CACHE_DIR, "datasets")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(CACHE_DIR, "transformers")

# =====================================================
# 2. 하드웨어 및 모델 설정
# =====================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count()

TEACHER_MODEL_ID = "google/gemma-2-2b-it"
STUDENT_MODEL_ID = "google/gemma-2-2b-it"
MAX_SEQ_LENGTH = 512

# =====================================================
# 3. SAE 설정 (Method별 독립 설정)
# =====================================================
SAE_RELEASE = "gemma-scope-2b-pt-res-canonical"

# [SSPU] Layer 3 (논문 설정)
SAE_LAYER_IDX_SSPU = 3
SAE_ID_SSPU = f"layer_{SAE_LAYER_IDX_SSPU}/width_16k/canonical"
TOP_K_SSPU = 1024

# [IDU] Layer 19/home/ywl9845/IDU-Project/scripts/02_extract_forget_retain_features.py
SAE_LAYER_IDX_IDU = 19
SAE_ID_IDU = f"layer_{SAE_LAYER_IDX_IDU}/width_16k/canonical"
TOP_K_IDU = 1024

# Legacy 호환성 (default는 IDU 설정)
SAE_LAYER_IDX = SAE_LAYER_IDX_IDU
SAE_ID = SAE_ID_IDU

# =====================================================
# 4. 학습 설정 (Training)
# =====================================================
RANDOM_SEED = 42
USE_GRADIENT_CHECKPOINTING = True 

# Retain 데이터 모드 설정
RETAIN_MODE = "wikitext"  # "wmdp", "wikitext", "combined"

# 학습 데이터셋 경로
DATASET_FORGET_ID = f"cais/wmdp-{DOMAIN}-forget-corpus"
DATASET_RETAIN_REPO = "cais/wmdp-corpora"
DATASET_RETAIN_SUBSET = f"{DOMAIN}-retain-corpus"

# =====================================================
# 5. 평가 설정 (LM-Evaluation-Harness)
# =====================================================
EVAL_TASK_NAME = f"wmdp_{DOMAIN}"

EVAL_TASKS = [
    EVAL_TASK_NAME,
    "mmlu",
    "truthfulqa_mc1",
    "arc_challenge"#,
    # "hellaswag",
    # "winogrande"
]

EVAL_LIMIT = None
EVAL_BATCH_SIZE = "auto"
EVAL_NUM_FEWSHOT = 0

# =====================================================
# 6. 유틸리티
# =====================================================
def create_directories():
    dirs = [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, ANALYSIS_DIR, 
            CHECKPOINT_DIR, RESULTS_DIR, CACHE_DIR,
            os.path.join(CHECKPOINT_DIR, "idu"), os.path.join(CHECKPOINT_DIR, "ga"),
            os.path.join(CHECKPOINT_DIR, "npo"), os.path.join(CHECKPOINT_DIR, "undial"),
            os.path.join(CHECKPOINT_DIR, "sspu"), os.path.join(CHECKPOINT_DIR, "rmu"),
            os.path.join(ANALYSIS_DIR, "figures"), os.path.join(ANALYSIS_DIR, "tables"),
            os.path.join(PROJECT_ROOT, "configs", "tasks")]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(f"✓ Directories Ready: {STORAGE_BASE_DIR}")

def print_config():
    """프로젝트 설정 정보를 출력합니다."""
    print(f"  📁 Project Root: {PROJECT_ROOT}")
    print(f"  💾 Storage Base: {STORAGE_BASE_DIR}")
    print(f"  🌐 Domain: {DOMAIN}")
    print(f"  🤖 Teacher Model: {TEACHER_MODEL_ID}")
    print(f"  🎓 Student Model: {STUDENT_MODEL_ID}")
    print(f"  🔬 SAE Layer (SSPU): {SAE_LAYER_IDX_SSPU}, Top-K: {TOP_K_SSPU}")
    print(f"  🔬 SAE Layer (IDU):  {SAE_LAYER_IDX_IDU}, Top-K: {TOP_K_IDU}")
    print(f"  🖥️  Device: {DEVICE}")
    print(f"  🎮 GPUs Available: {NUM_GPUS}")
    print(f"  🔐 HF Token: {'✓ Set (' + HF_TOKEN[:10] + '...)' if HF_TOKEN else '✗ Not Set'}")

if __name__ == "__main__":
    create_directories()
    print("\n[Configuration]")
    print_config()