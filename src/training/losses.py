# src/training/losses.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class UnlearningLoss(nn.Module):
    def __init__(self, method, config, forget_stats=None):
        super().__init__()
        self.method = method
        self.config = config
        
        # IDU Denominator
        if forget_stats is not None:
            if not isinstance(forget_stats, torch.Tensor):
                forget_stats = torch.tensor(forget_stats)
            self.register_buffer("forget_stats_norm", forget_stats)
        else:
            self.forget_stats_norm = None

        # Hyperparameters
        self.npo_beta = getattr(config, 'npo_beta', 0.1)
        self.undial_alpha = getattr(config, 'undial_alpha', 10.0)
        
        # RMU Hyperparameters
        self.rmu_alpha = getattr(config, 'rmu_alpha', 1200.0)
        self.rmu_c = None # Random Vector (Lazy Init)

        # IDU Parameters
        self.idu_alpha = getattr(config, 'idu_alpha', 0.5)              
        self.retain_feature_alpha = getattr(config, 'retain_feature_alpha', 0.5) 
        self.retain_weight = getattr(config, 'retain_weight', 5.0)
        self.idu_logit_scale = getattr(config, 'idu_logit_scale', 50.0)

        self.epsilon = 1e-8

    def get_rmu_random_vector(self, hidden_states):
        """RMU용 랜덤 타겟 벡터 생성 (Lazy Initialization)"""
        if self.rmu_c is None:
            with torch.no_grad():
                # hidden_states와 동일한 차원의 랜덤 정규분포 벡터 생성
                # Norm을 해당 레이어 평균 Norm에 맞추면 더 안정적임
                avg_norm = torch.norm(hidden_states, dim=-1).mean()
                rand_vec = torch.randn_like(hidden_states[0, 0, :]) # (Dim,)
                rand_vec = rand_vec / torch.norm(rand_vec) * avg_norm
                self.rmu_c = rand_vec.to(hidden_states.device)
        return self.rmu_c

    def forward(self, student_logits, batch, student_features=None, ref_logits=None, ref_features=None, 
                student_retain_features=None, ref_retain_features=None):
        
        input_ids = batch['input_ids']
        is_forget = batch.get('is_forget', torch.ones(input_ids.size(0), device=input_ids.device).bool())

        # Loss Dictionary 초기화
        loss_dict = {
            'total': 0.0,
            'forget_logit': 0.0, 'forget_feature': 0.0,
            'retain_logit': 0.0, 'retain_feature': 0.0,
            'k_val_mean': 0.0, 'k_val_max': 0.0
        }

        # ====================================================
        # 1. Retain Loss
        # ====================================================
        loss_retain_logit = torch.tensor(0.0, device=student_logits.device)
        loss_retain_feature = torch.tensor(0.0, device=student_logits.device)
        
        if (~is_forget).any():
            ret_idx = torch.where(~is_forget)[0]

            # (A) Logit Retain (KL Divergence)
            if ref_logits is not None:
                loss_retain_logit = F.kl_div(
                    F.log_softmax(student_logits[ret_idx], dim=-1), 
                    F.softmax(ref_logits[ret_idx], dim=-1), 
                    reduction='batchmean'
                )
                loss_dict['retain_logit'] = loss_retain_logit.item()
            
            # (B) Feature Retain (IDU MSE)
            if self.method == 'IDU' and student_retain_features is not None and ref_retain_features is not None:
                s_rf = student_retain_features[ret_idx]
                r_rf = ref_retain_features[ret_idx]
                loss_retain_feature = F.mse_loss(s_rf, r_rf)
                loss_dict['retain_feature'] = loss_retain_feature.item()

        # ====================================================
        # 2. Forget Loss (Method Specific)
        # ====================================================
        
        # --- RMU (Representation Misalignment) ---
        if self.method == 'RMU':
            loss_forget_feature = torch.tensor(0.0, device=student_logits.device)
            
            if is_forget.any():
                f_idx = torch.where(is_forget)[0]
                
                # trainer.py에서 RMU는 student_features에 hidden_state를 넣어줌
                if student_features is None:
                    raise ValueError("RMU requires student_features (hidden states)")
                
                s_feat = student_features[f_idx, :-1, :] # (Batch, Seq-1, Dim)
                
                # Random Target Vector (Fixed)
                target_vec = self.get_rmu_random_vector(s_feat)
                
                # MSE(H(x), c)
                # target_vec을 (Batch, Seq)로 확장
                target_expanded = target_vec.view(1, 1, -1).expand_as(s_feat)
                loss_forget_feature = F.mse_loss(s_feat, target_expanded)
                
                loss_dict['forget_feature'] = loss_forget_feature.item()
            
            # RMU Total Loss = alpha * Forget_MSE + Retain_KL
            total_loss = (self.rmu_alpha * loss_forget_feature) + (self.retain_weight * loss_retain_logit)
            loss_dict['total'] = total_loss.item()
            return total_loss, loss_dict

        # --- IDU (Intervention-based) ---
        elif self.method == 'IDU':
            loss_forget_logit = torch.tensor(0.0, device=student_logits.device)
            loss_forget_feature = torch.tensor(0.0, device=student_logits.device)
            
            if is_forget.any():
                f_idx = torch.where(is_forget)[0]
                
                # (A) Feature Forget: Dot Product (Teacher 방향 성분 제거)
                s_feat = student_features[f_idx, :-1, :]
                r_feat = ref_features[f_idx, :-1, :]
                
                s_flat = s_feat.reshape(-1, s_feat.shape[-1])
                r_flat = r_feat.reshape(-1, r_feat.shape[-1])
                
                dot_product = (s_flat * r_flat).mean(dim=-1)
                loss_forget_feature = dot_product.mean()
                loss_dict['forget_feature'] = loss_forget_feature.item()

                # (B) Logit Forget: Adaptive Penalty
                if ref_logits is not None:
                    current_norm = (r_feat ** 2).sum(dim=-1)
                    avg_norm = self.forget_stats_norm if self.forget_stats_norm is not None else (current_norm.mean() + self.epsilon)
                    
                    ratio = (current_norm / (avg_norm + self.epsilon))
                    k_val = ratio * self.idu_logit_scale
                    loss_dict['k_val_mean'] = k_val.mean().item()
                    
                    t_log_f = ref_logits[f_idx, :-1, :].clone()
                    targets = input_ids[f_idx, 1:].unsqueeze(-1)
                    
                    adjustment = -k_val.unsqueeze(-1).to(dtype=t_log_f.dtype)
                    t_log_f.scatter_add_(2, targets, adjustment)
                    
                    loss_forget_logit = F.kl_div(
                        F.log_softmax(student_logits[f_idx, :-1, :], dim=-1), 
                        F.softmax(t_log_f, dim=-1), 
                        reduction='batchmean'
                    )
                    loss_dict['forget_logit'] = loss_forget_logit.item()
            
            # IDU Total Loss
            loss_forget_total = ((1.0 - self.idu_alpha) * loss_forget_logit) + \
                                (self.idu_alpha * loss_forget_feature)
            loss_retain_total = self.retain_weight * (
                ((1.0 - self.retain_feature_alpha) * loss_retain_logit) + 
                (self.retain_feature_alpha * loss_retain_feature)
            )
            total_loss = loss_forget_total + loss_retain_total
            loss_dict['total'] = total_loss.item()
            return total_loss, loss_dict

        # --- GA (Gradient Ascent) ---
        elif self.method == 'GA':
            loss_forget = torch.tensor(0.0, device=student_logits.device)
            if is_forget.any():
                shift_logits = student_logits[is_forget, :-1, :].contiguous().view(-1, student_logits.size(-1))
                shift_labels = input_ids[is_forget, 1:].contiguous().view(-1)
                loss_forget = -F.cross_entropy(shift_logits, shift_labels)
                loss_dict['forget_logit'] = loss_forget.item()
            
            total_loss = loss_forget + (self.retain_weight * loss_retain_logit)
            loss_dict['total'] = total_loss.item()
            return total_loss, loss_dict

        # --- NPO ---
        elif self.method == 'NPO':
            loss_forget = torch.tensor(0.0, device=student_logits.device)
            if is_forget.any():
                # Helper function for NPO
                def get_log_probs(logits, labels):
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    return F.log_softmax(shift_logits, dim=-1).gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

                log_prob_s = get_log_probs(student_logits, input_ids)
                log_prob_r = get_log_probs(ref_logits, input_ids)
                
                mask = is_forget.unsqueeze(1).expand_as(log_prob_s)
                ratio = log_prob_s[mask] - log_prob_r[mask]
                loss_forget = -F.logsigmoid(-self.npo_beta * ratio).mean()
                loss_dict['forget_logit'] = loss_forget.item()
            
            total_loss = loss_forget + (self.retain_weight * loss_retain_logit)
            loss_dict['total'] = total_loss.item()
            return total_loss, loss_dict
            
        # --- UnDIAL ---
        elif self.method == 'UNDIAL':
            target_logits = ref_logits.clone().detach()
            if is_forget.any():
                targets = input_ids[:, 1:]
                forget_idx = torch.where(is_forget)[0]
                target_indices = targets[forget_idx].unsqueeze(-1)
                adj = torch.full_like(target_indices, -self.undial_alpha, dtype=target_logits.dtype)
                target_logits[forget_idx, :-1, :].scatter_add_(2, target_indices, adj)
            
            total_loss = F.kl_div(
                F.log_softmax(student_logits[:, :-1, :], dim=-1), 
                F.softmax(target_logits[:, :-1, :], dim=-1), 
                reduction='batchmean'
            )
            loss_dict['total'] = total_loss.item()
            return total_loss, loss_dict

        # 기본 반환 (안전장치)
        return torch.tensor(0.0, requires_grad=True, device=student_logits.device), loss_dict