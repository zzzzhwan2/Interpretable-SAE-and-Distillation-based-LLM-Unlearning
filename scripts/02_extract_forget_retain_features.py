#!/usr/bin/env python3
# scripts/02_extract_forget_retain_features.py

import sys
import os
import torch
import argparse
import yaml
import json
import gc
import math
from types import SimpleNamespace
from torch.utils.data import DataLoader
import random
import numpy as np

# 프로젝트 루트 경로 설정
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.config as config
from src.models import TeacherModel, SAEWrapper
from src.data import get_dataset_loader, UnlearningDataset, collate_fn
from src.analysis.feature_selector import calculate_feature_stats, get_indices_from_stats

# 참고용 임계값 (필터링에는 사용하지 않음)
NOISE_THRESHOLD = 1e-3 

def load_config(config_path):
    """YAML 설정 파일 로드"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as f:
        cfg_dict = yaml.safe_load(f)
    return SimpleNamespace(**cfg_dict)

def analyze_and_save_feature_stats(f_mean, r_mean, indices, score_tensor, method_name, mode="Forget", top_k=50, verbose=True):
    """
    [Feature 분석 및 저장]
    mode: "Forget" (Top-K) 또는 "Retain" (Bottom-K)
    파일명과 출력 메시지를 mode에 따라 분리함.
    """
    eps = 1e-8
    
    # 인덱스에 해당하는 점수 추출
    selected_scores = score_tensor[indices]
    
    all_feature_list = []
    for rank, idx in enumerate(indices, 1):
        idx_item = idx.item()
        f_val = f_mean[idx].item()
        r_val = r_mean[idx].item()
        
        # 1. 원본 값
        diff_val = abs(f_val - r_val)
        ratio_val = f_val / (r_val + eps)
        
        # 2. 로그 변환 (점수 근거)
        log_diff_val = math.log(diff_val + 1.0)
        
        if ratio_val <= 0: log_ratio_val = -99.9
        else: log_ratio_val = math.log(ratio_val + eps)
        
        # 3. 점수
        score_val = score_tensor[idx].item()
        
        all_feature_list.append({
            'rank': rank,
            'feature_id': idx_item,
            'f_mean': f_val,
            'r_mean': r_val,
            'diff': diff_val,
            'ratio': ratio_val,
            'log_diff': log_diff_val,
            'log_ratio': log_ratio_val,
            'score': score_val
        })

    # 노이즈 분석
    noise_count = ((f_mean < NOISE_THRESHOLD) & (r_mean < NOISE_THRESHOLD)).sum().item()
    selected_noise = ((f_mean[indices] < NOISE_THRESHOLD) & 
                      (r_mean[indices] < NOISE_THRESHOLD)).sum().item()

    if verbose:
        print(f"\n{'='*100}")
        # [수정] 제목에 MODE (Forget/Retain) 표시
        print(f"FEATURE SELECTION STATISTICS ({mode.upper()}) - {method_name} (Top-{top_k})")
        print(f"{'='*100}")
        
        print(f"\n[Selected Score Stats]")
        print(f"  Min:    {selected_scores.min().item():.4f}")
        print(f"  Max:    {selected_scores.max().item():.4f}")
        print(f"  Mean:   {selected_scores.mean().item():.4f}")
        
        header = f"{'Rank':<5} {'FeatID':<8} {'F_mean':<8} {'R_mean':<8} {'Diff':<8} {'Ratio':<8} | {'Ln(Diff)':<8} {'Ln(Rat)':<8} | {'Score':<8}"
        
        print(f"\n[Top 10 Features Detail ({mode})]")
        print(header)
        print("-" * len(header))
        
        # 상위 10개 출력
        for item in all_feature_list[:10]:
            print(f"{item['rank']:<5} {item['feature_id']:<8} {item['f_mean']:<8.2f} {item['r_mean']:<8.2f} "
                f"{item['diff']:<8.2f} {item['ratio']:<8.1f} | "
                f"{item['log_diff']:<8.2f} {item['log_ratio']:<8.2f} | {item['score']:<8.2f}")
        
        # =================================================================
        # [추가됨] 하위 10개 (Boundary Check) 출력 코드
        # =================================================================
        print(f"\n[Bottom 10 Features Detail ({mode}) - Checking Boundary]")
        print(header) # 헤더 재사용
        print("-" * len(header))
        
        # 리스트의 마지막 10개 슬라이싱 (Top-K개 중 하위 10개)
        for item in all_feature_list[-10:]:
            print(f"{item['rank']:<5} {item['feature_id']:<8} {item['f_mean']:<8.2f} {item['r_mean']:<8.2f} "
                f"{item['diff']:<8.2f} {item['ratio']:<8.1f} | "
                f"{item['log_diff']:<8.2f} {item['log_ratio']:<8.2f} | {item['score']:<8.2f}")
        # =================================================================

        print(f"\n[Reference Stats]")
        print(f"  Total Noise Features (<{NOISE_THRESHOLD}): {noise_count}")
        print(f"  Selected Low Activation Features: {selected_noise}")
        print(f"{'='*100}\n")
    
    # JSON 저장
    stats_dict = {
        'method': method_name,
        'mode': mode,  # [수정] 모드 저장
        'top_k': top_k,
        'selected': {
            'score_min': selected_scores.min().item(),
            'score_max': selected_scores.max().item(),
            'score_mean': selected_scores.mean().item(),
        },
        'features': all_feature_list,
        'noise_reference': {
            'threshold': NOISE_THRESHOLD,
            'total_noise': noise_count,
            'selected_low_act': selected_noise
        }
    }
    
    os.makedirs(config.ANALYSIS_DIR, exist_ok=True)
    # [수정] 파일명에 mode (Forget/Retain) 추가하여 덮어쓰기 방지
    stats_path = os.path.join(config.ANALYSIS_DIR, f'feature_selection_stats_{method_name}_{mode}.json')
    
    with open(stats_path, 'w') as f:
        json.dump(stats_dict, f, indent=2)
    
    if verbose:
        print(f"✅ {mode} statistics saved to {stats_path}\n")
    
    return stats_dict

def main():
    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/idu_config.yaml", 
                        help="Path to config file")
    args = parser.parse_args()
    
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(config.PROJECT_ROOT, config_path)
    
    print(f"📂 Loading config from: {config_path}")
    file_cfg = load_config(config_path)
    
    print("="*70)
    print("🔍 Universal Feature Extraction (SSPU & IDU)")
    print("="*70)
    
    # 1. Load Teacher Model
    print("\n📦 Loading Teacher Model...")
    teacher = TeacherModel()
    
    # 2. Load Data
    print("\n📊 Loading datasets...")
    forget_texts, retain_texts = get_dataset_loader(config.DOMAIN, n_samples=None)
    
    forget_ds = UnlearningDataset(forget_texts, teacher.tokenizer, max_length=config.MAX_SEQ_LENGTH)
    retain_ds = UnlearningDataset(retain_texts, teacher.tokenizer, max_length=config.MAX_SEQ_LENGTH)
    
    forget_loader = DataLoader(forget_ds, batch_size=8, collate_fn=collate_fn)
    retain_loader = DataLoader(retain_ds, batch_size=8, collate_fn=collate_fn)

    # =========================================================================
    # [Process 1] SSPU Feature Extraction
    # =========================================================================
    print("\n" + "="*70)
    print(f"🔹 Processing SSPU (Layer {config.SAE_LAYER_IDX_SSPU})")
    print("="*70)
    
    config.SAE_ID = config.SAE_ID_SSPU
    sae_sspu = SAEWrapper(device=teacher.device)
    
    print(f"\n🔄 Calculating feature statistics for SSPU (Layer {config.SAE_LAYER_IDX_SSPU})...")
    f_mean_sspu, r_mean_sspu = calculate_feature_stats(
        forget_loader, retain_loader, teacher, sae_sspu, config.SAE_LAYER_IDX_SSPU
    )
    
    # SSPU Score
    sspu_top, sspu_retain, sspu_scores = get_indices_from_stats(
        f_mean_sspu, r_mean_sspu, config.TOP_K_SSPU, method='SSPU'
    )
    sspu_stats = f_mean_sspu[sspu_top]
    
    # [수정] SSPU 저장 시 mode="Forget" 명시
    analyze_and_save_feature_stats(f_mean_sspu, r_mean_sspu, sspu_top, sspu_scores, 
                                   'SSPU', mode="Forget", top_k=config.TOP_K_SSPU, verbose=True)
    
    sspu_path = os.path.join(config.ANALYSIS_DIR, "forget_features_SSPU.pt")
    torch.save({
        'indices': sspu_top.cpu(),
        'retain_indices': sspu_retain.cpu(), 
        'stats': sspu_stats.cpu()
    }, sspu_path)
    print(f"✅ Saved SSPU features to: {sspu_path}")
    
    del sae_sspu, f_mean_sspu, r_mean_sspu
    torch.cuda.empty_cache()
    gc.collect()

    # =========================================================================
    # [Process 2] IDU Feature Extraction
    # =========================================================================
    print("\n" + "="*70)
    print(f"🔹 Processing IDU (Layer {config.SAE_LAYER_IDX_IDU})")
    print("="*70)
    
    config.SAE_ID = config.SAE_ID_IDU
    sae_idu = SAEWrapper(device=teacher.device)
    
    # 1. [Selection] 통계 계산
    print(f"\n🔄 [Step 1] Selecting Top-K features for IDU...")
    f_mean_idu, r_mean_idu = calculate_feature_stats(
        forget_loader, retain_loader, teacher, sae_idu, config.SAE_LAYER_IDX_IDU, 
        forget_indices=None
    )
    
    # 2. [Extraction] Top-K(Forget), Bottom-K(Retain), Scores 추출
    idu_top, idu_retain, idu_scores = get_indices_from_stats(
        f_mean_idu, r_mean_idu, config.TOP_K_IDU, method='IDU'
    )
    
    # 3. [Calibration] 분모(Global Norm) 계산
    print(f"\n🔄 [Step 2] Calibrating Global Norm Stats (Denom) for IDU Loss...")
    global_norm_scalar = calculate_feature_stats(
        forget_loader, retain_loader, teacher, sae_idu, config.SAE_LAYER_IDX_IDU,
        forget_indices=idu_top
    )
    
    # 4. 분석 결과 JSON 저장
    # [수정] Forget (Top-K) 저장
    analyze_and_save_feature_stats(f_mean_idu, r_mean_idu, idu_top, idu_scores, 
                                   'IDU', mode="Forget", top_k=config.TOP_K_IDU, verbose=True)
    
    # [수정] Retain (Bottom-K) 저장 (존재할 경우)
    if len(idu_retain) > 0:
        analyze_and_save_feature_stats(f_mean_idu, r_mean_idu, idu_retain, idu_scores, 
                                       'IDU', mode="Retain", top_k=len(idu_retain), verbose=True)
    
    # 5. .pt 파일 저장
    idu_path = os.path.join(config.ANALYSIS_DIR, "forget_features_IDU.pt")
    
    if not torch.is_tensor(global_norm_scalar):
        global_norm_scalar = torch.tensor(global_norm_scalar)
        
    torch.save({
        'indices': idu_top.cpu(),
        'retain_indices': idu_retain.cpu(),
        'stats': global_norm_scalar.cpu()
    }, idu_path)
    
    print(f"✅ Saved IDU features & stats to: {idu_path}")
    print(f"   (Global Norm Denominator: {global_norm_scalar.item():.4f})")

    print("\n" + "="*70)
    print("🎉 All feature extractions complete!")

if __name__ == "__main__":
    main()