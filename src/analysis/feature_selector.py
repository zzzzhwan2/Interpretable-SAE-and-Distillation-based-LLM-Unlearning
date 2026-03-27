# src/analysis/feature_selector.py

import torch
from tqdm import tqdm

def calculate_feature_stats(forget_loader, retain_loader, teacher, sae, layer_idx, forget_indices=None):
    """
    SAE Feature 통계를 계산하는 함수.
    
    Mode 1 (Selection): forget_indices가 None일 때 -> 특징 선택을 위한 차원별 평균 계산 (f_mean, r_mean 벡터 반환)
    Mode 2 (Calibration): forget_indices가 있을 때 -> IDU Loss의 분모(Global Norm) 계산 (Scalar 반환)
    """
    device = teacher.device
    teacher.eval()
    
    # [Mode 2: Calibration] 이미 선택된 특징들에 대한 '전체 토큰 Norm 평균' 계산
    # IDU Loss의 k값 계산 시 분모로 사용됨
    if forget_indices is not None:
        print(f"📊 [Calibration] Calculating Global L2 Norm Average for selected {len(forget_indices)} features...")
        
        total_norm_sum = 0.0
        total_token_count = 0
        
        with torch.no_grad():
            for batch in tqdm(forget_loader, desc="   Computing Global Norm Stats"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                
                # 1. Teacher Forward
                outputs = teacher.model(input_ids, attention_mask=attention_mask, output_hidden_states=True)
                hidden_states = outputs.hidden_states[layer_idx + 1]
                
                # 2. SAE Encoding
                features = sae.encode(hidden_states)
                
                # 3. Slicing: 우리가 관심 있는 '유해 특징'들만 남김
                selected_features = torch.index_select(features, 2, forget_indices.to(device))
                
                # # 4. L2 Norm Calculation (PDF 논문 정의: 길이)
                # token_norms = torch.norm(selected_features, p=2, dim=-1)
                
                # # 5. Masking (패딩 토큰 제외)
                # mask = attention_mask.bool()
                # valid_norms = token_norms[mask]
                
                # # 6. Accumulate
                # total_norm_sum += valid_norms.sum().item()
                # total_token_count += valid_norms.numel()

                # [수정] Norm 대신 제곱합(Squared L2 Norm)을 구하도록 변경
                # 4. dim=-1 방향으로 제곱한 뒤 합을 구하면 됩니다.
                token_norms_sq = (selected_features ** 2).sum(dim=-1)

                # 5. Masking (패딩 토큰 제외)
                mask = attention_mask.bool()
                valid_norms_sq = token_norms_sq[mask]  # 변수명 변경 (norms -> norms_sq)

                # 6. Accumulate
                total_norm_sum += valid_norms_sq.sum().item() # 제곱된 값들의 합을 누적
                total_token_count += valid_norms_sq.numel()
        
        # 7. Final Global Average
        if total_token_count == 0: total_token_count = 1
        global_avg_norm = total_norm_sum / total_token_count
        
        print(f"   ✓ Processed {total_token_count} valid tokens.")
        print(f"   ✓ Global Average L2 Norm (Denom): {global_avg_norm:.6f}")
        
        return global_avg_norm

    # [Mode 1: Selection] 기존 로직 (특징을 고르기 위한 통계)
    else:
        print(f"📊 [Selection] Calculating per-feature statistics for Layer {layer_idx}...")
        f_sum = None
        r_sum = None
        f_count = 0
        r_count = 0
        
        # 1. Forget Data Stats
        with torch.no_grad():
            for batch in tqdm(forget_loader, desc="   Computing Forget Feature Means"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                
                outputs = teacher.model(input_ids, attention_mask=attention_mask, output_hidden_states=True)
                hidden_states = outputs.hidden_states[layer_idx + 1]
                
                features = sae.encode(hidden_states)
                
                # 특징 선택용으로는 Max 값 기준이 유효함
                batch_max = features.max(dim=1).values
                
                if f_sum is None:
                    f_sum = batch_max.sum(dim=0)
                else:
                    f_sum += batch_max.sum(dim=0)
                f_count += batch_max.size(0)
        
        # 2. Retain Data Stats
        with torch.no_grad():
            for batch in tqdm(retain_loader, desc="   Computing Retain Feature Means"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                
                outputs = teacher.model(input_ids, attention_mask=attention_mask, output_hidden_states=True)
                hidden_states = outputs.hidden_states[layer_idx + 1]
                
                features = sae.encode(hidden_states)
                
                batch_max = features.max(dim=1).values
                
                if r_sum is None:
                    r_sum = batch_max.sum(dim=0)
                else:
                    r_sum += batch_max.sum(dim=0)
                r_count += batch_max.size(0)
        
        if f_count == 0: f_count = 1
        if r_count == 0: r_count = 1
            
        f_mean = f_sum / f_count
        r_mean = r_sum / r_count
        
        return f_mean, r_mean


def get_indices_from_stats(f_mean, r_mean, top_k, method='IDU'):
    """
    [최적화됨: Double Log Score]
    강도(Strength)와 선택성(Selectivity)의 균형을 맞춰 SOTA급 피처 선별
    Score = log(|F-R| + 1) * log(F/R)
    """
    eps = 1e-8
    
    if method == 'SSPU':
        # SSPU 방식 (기존 논문 구현 유지)
        score = (f_mean ** 2) / (r_mean ** 2 + eps)
        _, forget_indices = torch.topk(score, k=top_k, largest=True)
        retain_indices = torch.tensor([], device=f_mean.device, dtype=torch.long)
        
    else: # IDU (Improved for SOTA)
        # 1. Double Log Score 계산
        # 강도(Strength): 로그 스케일로 압축 (+1은 log(0) 방지)
        diff = torch.abs(f_mean - r_mean)
        log_strength = torch.log(diff + 1.0) 
        
        # 선택성(Selectivity): 비율의 로그
        ratio = f_mean / (r_mean + eps)
        log_selectivity = torch.log(ratio + eps)
        
        # 최종 점수: 두 로그 값의 곱
        score = log_strength * log_selectivity
        
        # 2. Simplified Safety Filter (보고서 5.3 상호의존성 문제 해결)
        # 복잡한 조건 제거 -> 최소 비율 5배 조건만 유지 (치명적 오류 방지용)
        # min_ratio_guard = 5.0
        # unsafe_mask = (ratio < min_ratio_guard)
        
        # score[unsafe_mask] = -float('inf')
        
        # 3. Top-K 추출 (Forget Features)
        _, forget_indices = torch.topk(score, k=top_k, largest=True)
        
        # 4. Retain Features 추출 (대칭 논리 적용)
        # Retain 쪽으로 강하고 선택적인 피처 추출
        diff_r = torch.abs(r_mean - f_mean)
        ratio_r = r_mean / (f_mean + eps)
        score_r = torch.log(diff_r + 1.0) * torch.log(ratio_r + eps)
        
        _, retain_indices = torch.topk(score_r, k=top_k, largest=True)
    
    return forget_indices, retain_indices, score


#def get_indices_from_stats(f_mean, r_mean, top_k, method='IDU'):
#    """
#    [최적화됨] 단일 수식으로 Top-K(Forget)와 Bottom-K(Retain) 동시 추출
#    반환값: (forget_indices, retain_indices, score_tensor)
#    """
#    eps = 1e-8
    
#    if method == 'SSPU':
#        # SSPU 방식 (기존 유지)
#        score = (f_mean ** 2) / (r_mean ** 2 + eps)
        
#        # Top-K (Forget)
#        _, forget_indices = torch.topk(score, k=top_k, largest=True)
#        # SSPU는 Retain을 별도 방식으로 뽑거나 사용하지 않을 수 있음 (여기선 빈 텐서)
#        retain_indices = torch.tensor([], device=f_mean.device, dtype=torch.long)
        
#    else: # IDU
#        # 1. 단일 수식 계산 (IDU Score)
#        # 양수(+)는 Forget 지향, 음수(-)는 Retain 지향
#        diff = torch.abs(f_mean - r_mean)
#        ratio_log = torch.log(f_mean / (r_mean + eps) + eps)
        
#        # Score = 강도(Diff) * 방향(LogRatio)
#        score = diff * ratio_log
        
#        # 2. Top-K 추출 (Forget Features) -> 가장 큰 양수
#        _, forget_indices = torch.topk(score, k=top_k, largest=True)
        
#        # 3. Bottom-K 추출 (Retain Features) -> 가장 작은 음수
#        _, retain_indices = torch.topk(score, k=top_k, largest=False)
    
#    return forget_indices, retain_indices, score


def compute_layer_separation_score(f_mean, r_mean, top_k=30):
    """
    레이어 선정 실험용 분리도 계산
    """
    eps = 1e-8
    
    # IDU Score 수식과 동일하게 계산
    diff_forget = torch.abs(f_mean - r_mean)
    ratio_forget = f_mean / (r_mean + eps)
    score_forget = diff_forget * torch.log(ratio_forget + eps)
    
    # Top-K 평균 점수를 반환
    top_k_scores = torch.topk(score_forget, k=min(top_k, len(score_forget))).values
    separation_score = top_k_scores.mean().item()
    
    return separation_score