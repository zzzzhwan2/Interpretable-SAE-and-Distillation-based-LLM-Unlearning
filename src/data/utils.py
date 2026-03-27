# src/data/utils.py

import os
import sys
import random
from datasets import load_dataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def load_raw_data(dataset_name, split="train", subset=None):
    print(f"📂 Loading dataset: {dataset_name} (subset={subset})...")
    try:
        dataset = load_dataset(
            dataset_name, 
            subset, 
            split=split, 
            cache_dir=config.CACHE_DIR,
            trust_remote_code=True,
            token=config.HF_TOKEN
        )
        return dataset
    except Exception as e:
        print(f"❌ Error loading {dataset_name}: {e}")
        sys.exit(1)

def get_dataset_loader(dataset_type="wmdp", n_samples=None):
    domain = config.DOMAIN
    print(f"\n⬇️  Preparing Datasets for Domain: {domain.upper()}")
    
    forget_data = []
    retain_data = []

    # 1. Forget Data Load
    print(f"   - Forget: {config.DATASET_FORGET_ID}")
    raw_forget = load_raw_data(config.DATASET_FORGET_ID, split="train")
    col_f = 'text' if 'text' in raw_forget.column_names else 'content'
    forget_data = [str(x) for x in raw_forget[col_f]]

    # 2. Retain Data Load
    mode = config.RETAIN_MODE
    print(f"   👉 Retain Mode: {mode.upper()}")

    # (A) WMDP Retain
    print(f"   - Loading WMDP Retain (Reference): {config.DATASET_RETAIN_REPO}")
    raw_retain_wmdp = load_raw_data(
        config.DATASET_RETAIN_REPO, 
        split="train", 
        subset=config.DATASET_RETAIN_SUBSET
    )
    col_r = 'text' if 'text' in raw_retain_wmdp.column_names else 'content'
    wmdp_texts = [str(x) for x in raw_retain_wmdp[col_r] if x and len(str(x).strip()) > 0]
    
    # [수정] 기준 크기를 Forget 데이터 크기로 설정 (1:1 비율 강제)
    target_count = len(forget_data) 
    print(f"     -> Target Retain Size (Matched to Forget): {target_count}")

    # 모드별 데이터 수집
    temp_retain_pool = []
    
    # WMDP 추가
    if mode in ["wmdp", "combined"]:
        temp_retain_pool.extend(wmdp_texts)
        print(f"     -> Pool: Added {len(wmdp_texts)} WMDP samples")

    # Wikitext 추가
    if mode in ["wikitext", "combined"]:
        print(f"   - Loading Wikitext Retain: wikitext-2-raw-v1")
        raw_retain_wiki = load_raw_data("wikitext", split="train", subset="wikitext-2-raw-v1")
        all_wiki_texts = [str(x) for x in raw_retain_wiki['text'] if x and len(str(x).strip()) > 0]
        
        # Wikitext를 충분히 섞어서 Pool에 추가
        random.shuffle(all_wiki_texts)
        # Combined 모드일 경우 비율을 맞추기 위해 적절히 잘라서 넣거나 다 넣고 나중에 자름
        # 여기서는 Pool을 풍부하게 하기 위해 일정량 추가 (예: target_count 만큼)
        wiki_subset = all_wiki_texts[:len(wmdp_texts)] 
        temp_retain_pool.extend(wiki_subset)
        print(f"     -> Pool: Added {len(wiki_subset)} Wikitext samples")

    # 3. [핵심] 최종 Retain 데이터를 Forget 데이터 개수에 맞춰 샘플링 (1:1 강제)
    print(f"   🔀 Balancing Retain Data to match Forget Data ({len(forget_data)})...")
    if len(temp_retain_pool) < len(forget_data):
        print(f"   ⚠️ Warning: Not enough retain data ({len(temp_retain_pool)}) to match forget ({len(forget_data)})")
        retain_data = temp_retain_pool
    else:
        random.shuffle(temp_retain_pool)
        retain_data = temp_retain_pool[:len(forget_data)]

    # 4. n_samples 적용 (디버깅용)
    if n_samples:
        forget_data = forget_data[:n_samples]
        retain_data = retain_data[:n_samples]
    
    print(f"✅ Final Loaded: Forget={len(forget_data)}, Retain={len(retain_data)} (Ratio 1:1)")
    return forget_data, retain_data