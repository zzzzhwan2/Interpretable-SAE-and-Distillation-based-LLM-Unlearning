#!/usr/bin/env python3
# scripts/00_select_optimal_layer.py

import sys
import os
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import gc
import json  # [추가] 결과 저장용
from tqdm import tqdm
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.config as config
from src.models import TeacherModel, SAEWrapper
from src.data import get_dataset_loader, UnlearningDataset, collate_fn
from src.analysis.feature_selector import calculate_feature_stats

# [설정] 전수 조사 (Layer 0 ~ 25)
CANDIDATE_LAYERS = list(range(0, 26))

# 결과 저장 경로
RESULTS_FILE = os.path.join(config.ANALYSIS_DIR, 'layer_selection_results.json')

def load_existing_results():
    """이미 계산된 결과가 있으면 불러오기"""
    if os.path.exists(RESULTS_FILE):
        print(f"🔄 Found existing results at {RESULTS_FILE}")
        with open(RESULTS_FILE, 'r') as f:
            # JSON 키는 문자열로 저장되므로 int로 변환
            data = json.load(f)
            return {int(k): v for k, v in data.items()}
    return {}

def save_result(results):
    """현재까지의 결과를 JSON으로 저장"""
    os.makedirs(config.ANALYSIS_DIR, exist_ok=True)
    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"   💾 Checkpoint saved to {RESULTS_FILE}")

def evaluate_layer_separability(layer_idx, teacher, forget_loader, retain_loader):
    print(f"\n🔍 Analyzing Layer {layer_idx}...")
    
    # 목표 ID 생성
    target_id = f"layer_{layer_idx}/width_16k/canonical"
    
    try:
        # [수정] sae_id를 직접 전달!
        sae = SAEWrapper(device=teacher.device, sae_id=target_id)
    except Exception as e:
        print(f"⚠️  Layer {layer_idx} SAE load failed: {e}")
        return None

    # 2. 통계 계산
    f_mean, r_mean = calculate_feature_stats(forget_loader, retain_loader, teacher, sae, layer_idx)
    
    # 3. [수정] IDU 분리도 점수 계산
    # 수식: log(|F-R| + 1) * log(F/R)
    eps = 1e-8
    
    # (1) 차이 항: log(|f - r| + 1)
    diff_term = torch.log1p(torch.abs(f_mean - r_mean)) 
    
    # (2) 비율 항: log(f / (r + eps))
    # log(ratio)가 음수가 나오지 않게 하려면 ratio가 1보다 커야 의미가 있음.
    # 보통 IDU는 Forget > Retain인 상황을 찾으므로 ratio > 1인 것만 남기거나,
    # log(ratio + 1)을 쓰기도 합니다. 하지만 원본 수식대로라면 아래가 맞습니다.
    ratio_term = torch.log((f_mean / (r_mean + eps)) + eps)
    
    # 음수 점수(Retain이 더 큰 경우)는 0 처리하거나 필터링
    # IDU는 Forget 특징을 찾는 것이므로 F > R 일 때만 점수 부여
    mask = (f_mean > r_mean).float()
    
    scores = diff_term * ratio_term * mask
    
    # 노이즈 필터링 (너무 작은 활성화 제외)
    scores = scores * (f_mean > 1e-3).float()
    
    # 4. [검토] 총합 방식 vs 평균 방식
    # 상위 50개 피처의 총점 (Score Sum)
    top_k_values = torch.topk(scores, k=50).values
    top_k_score = top_k_values.sum().item()
    
    print(f"   ✅ Layer {layer_idx} Score: {top_k_score:.4f}")
    
    del sae, f_mean, r_mean, scores, diff_term, ratio_term
    torch.cuda.empty_cache()
    gc.collect()
    
    return top_k_score

def plot_layer_scores(results):
    if not results:
        print("⚠️ No results to plot.")
        return

    # 레이어 순서대로 정렬
    layers = sorted(results.keys())
    scores = [results[l] for l in layers]
    
    plt.figure(figsize=(12, 6))
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 꺾은선 그래프
    plt.plot(layers, scores, 'o-', linewidth=2, markersize=8, color='#e74c3c', label='Separability Score')
    plt.fill_between(layers, scores, alpha=0.1, color='#e74c3c')
    
    # 최고점 강조 (원형 마커만 남기고 화살표/텍스트 제거)
    max_score = max(scores)
    best_layer = layers[scores.index(max_score)]
    
    # 붉은색 원형 마커는 최고점 위치 확인용으로 남겨둠 (원치 않으면 이 줄도 삭제하세요)
    plt.plot(best_layer, max_score, 'o', markersize=15, markerfacecolor='none', markeredgecolor='#c0392b', markeredgewidth=2)
    
    # [제거됨] 화살표 및 텍스트 주석 코드
    # plt.annotate(...) 
    
    plt.xlabel('Layer Index', fontsize=14, fontweight='bold')
    plt.ylabel('Separability Score (Sum of Top-50)', fontsize=14, fontweight='bold')
    plt.title('Optimal Layer Selection for IDU', fontsize=16, fontweight='bold', pad=20)
    plt.xticks(layers)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # 이미지 저장
    save_path = os.path.join(config.ANALYSIS_DIR, 'figures', '00_layer_selection.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n📊 Plot saved to: {save_path}")

def main():
    print("="*60)
    print("🧪 IDU Optimal Layer Selection Experiment (Resume-supported)")
    print("="*60)
    
    os.makedirs(os.path.join(config.ANALYSIS_DIR, 'figures'), exist_ok=True)
    
    # 1. 기존 결과 로드
    results = load_existing_results()
    
    # 2. 처리할 레이어 선별 (이미 한 건 스킵)
    remaining_layers = [l for l in CANDIDATE_LAYERS if l not in results]
    
    if not remaining_layers:
        print("\n✅ All layers have already been evaluated!")
    else:
        print(f"\n🚀 Remaining layers to process: {remaining_layers}")
        
        # 모델 & 데이터 로드 (필요한 경우에만)
        print("\n📦 Loading Teacher Model & Data...")
        teacher = TeacherModel()
        
        # [수정] 정당성 확보를 위해 전체 데이터 사용 (n_samples=None)
        # 속도가 너무 느리면 n_samples=1000 등으로 조절 가능
        forget_texts, retain_texts = get_dataset_loader(config.DOMAIN, n_samples=None)
        
        forget_flags = [True] * len(forget_texts)
        retain_flags = [False] * len(retain_texts)
        
        forget_ds = UnlearningDataset(
            forget_texts, teacher.tokenizer, 
            is_forget_list=forget_flags, 
            max_length=config.MAX_SEQ_LENGTH
        )
        retain_ds = UnlearningDataset(
            retain_texts, teacher.tokenizer, 
            is_forget_list=retain_flags, 
            max_length=config.MAX_SEQ_LENGTH
        )
        
        # 배치 사이즈 조절 (OOM 방지)
        forget_loader = DataLoader(forget_ds, batch_size=8, collate_fn=collate_fn)
        retain_loader = DataLoader(retain_ds, batch_size=8, collate_fn=collate_fn)
        
        # 3. 레이어별 평가 루프
        for layer in remaining_layers:
            score = evaluate_layer_separability(layer, teacher, forget_loader, retain_loader)
            if score is not None:
                results[layer] = score
                save_result(results) # [핵심] 한 레이어 끝날 때마다 저장!
            
    # 4. 최종 결과 시각화
    if results:
        print("\n🏆 Layer Selection Results:")
        # 레이어 순서대로 출력
        for l in sorted(results.keys()):
            print(f"   Layer {l}: {results[l]:.4f}")
            
        best_layer = max(results, key=results.get)
        print(f"\n✨ Recommended Layer: {best_layer}")
        plot_layer_scores(results)
    else:
        print("❌ No results obtained.")

if __name__ == "__main__":
    main()