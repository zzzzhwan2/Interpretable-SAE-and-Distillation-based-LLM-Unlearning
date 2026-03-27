# src/training/sspu_trainer.py

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import wandb
import math

class SSPUTrainer:
    """
    SSPU (SAE-Guided Subspace Projection Unlearning) Trainer
    [Gradient Accumulation & Multi-GPU Support Added]
    """
    def __init__(self, 
                 student_model, 
                 teacher_model, 
                 sae_model, 
                 train_loader, 
                 config, 
                 optimizer,
                 scheduler=None,
                 forget_feature_indices=None):
        
        self.student = student_model
        self.frozen_teacher = teacher_model
        self.sae = sae_model
        self.train_loader = train_loader
        self.config = config
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = student_model.device
        
        # Gradient Accumulation Steps
        self.accumulation_steps = getattr(config, 'gradient_accumulation_steps', 4)
        
        # ====================================================
        # [수정] Config에서 직접 로드 (Default 제거)
        # ====================================================
        self.lambda_reg = float(config.sspu_lambda_reg)
        self.steering_coeff = float(config.sspu_steering_coeff)
        self.retain_weight = float(config.retain_weight)
        
        # 타겟 레이어 (Config 중앙 관리)
        self.layer_id = config.SAE_LAYER_IDX
        
        # 1. Subspace Basis 구축
        print("\n📐 Constructing SSPU Subspaces...")
        
        self.U_reg = self._compute_subspace_basis(forget_feature_indices, name="U_reg (Forget)")
        if self.U_reg is not None:
            self.U_reg = self.U_reg.to(dtype=torch.bfloat16)
        
        all_indices = torch.arange(self.sae.sae.cfg.d_sae, device=self.device)
        if forget_feature_indices is not None:
            mask = torch.ones(self.sae.sae.cfg.d_sae, dtype=torch.bool, device=self.device)
            mask[forget_feature_indices] = False
            retain_pool = all_indices[mask]
        else:
            retain_pool = all_indices
            
        n_random = min(1000, len(retain_pool))
        random_indices = retain_pool[torch.randperm(len(retain_pool))[:n_random]]
        
        self.U_perp = self._compute_subspace_basis(random_indices, name="U_perp (Random)")
        if self.U_perp is not None:
            self.U_perp = self.U_perp.to(dtype=torch.bfloat16)
        
        # 2. 초기 파라미터 저장
        print("💾 Caching initial parameters for Delta calculation...")
        self.initial_params = {}
        for n, p in self.student.model.named_parameters():
            if p.requires_grad:
                self.initial_params[n] = p.detach().cpu().clone()
        
        # 3. WandB
        if self.config.USE_WANDB:
            wandb.init(project="IDU_Project", name=f"SSPU_{getattr(config, 'seed', 42)}")

    def _compute_subspace_basis(self, feature_indices, name="Subspace"):
        if feature_indices is None or len(feature_indices) == 0:
            print(f"   ⚠️ No indices provided for {name}.")
            return None
            
        W_dec = self.sae.sae.W_dec.data
        indices = feature_indices.to(W_dec.device)
        vectors = W_dec[indices]
        V = vectors.T.float()
        
        try:
            Q, R = torch.linalg.qr(V)
            diag_R = torch.abs(torch.diag(R))
            rank = (diag_R > 1e-5).sum().item()
            U = Q[:, :rank].to(self.device)
            print(f"   ✓ {name} Constructed. Shape: {U.shape}, Rank: {rank}")
            return U
        except Exception as e:
            print(f"   ❌ Failed to construct {name}: {e}")
            return None

    def train(self, start_epoch=0):
        print(f"\n🚀 Starting SSPU Training (Accum: {self.accumulation_steps})...")
        
        # =========================================================
        # [추가] Layer-wise Freezing (SSPU)
        # 타겟 레이어(l)와 이전 2개 레이어(l-1, l-2)만 학습
        # =========================================================
        l = self.layer_id  # config.SAE_LAYER_IDX
        trainable_layers = [l, l-1, l-2]
        print(f"🔒 Freezing weights. Only training layers: {trainable_layers}")

        for name, param in self.student.model.named_parameters():
            param.requires_grad = False # 기본적으로 freeze
            
            if "layers." in name:
                try:
                    parts = name.split("layers.")
                    layer_num = int(parts[1].split(".")[0])
                    if layer_num in trainable_layers:
                        param.requires_grad = True
                except:
                    pass
        
        # 학습 가능한 파라미터 수 확인
        n_params = sum(p.numel() for p in self.student.model.parameters() if p.requires_grad)
        print(f"   -> Trainable params: {n_params:,}")

        if start_epoch > 0:
            print(f"   Resuming from Epoch {start_epoch + 1}")
            
        self.student.model.train()
        
        if hasattr(self.student.model, "gradient_checkpointing_disable"):
            self.student.model.gradient_checkpointing_disable()
        
        for epoch in range(start_epoch, self.config.NUM_EPOCHS):
            self.train_epoch(epoch)
            self.save_checkpoint(epoch)

    def train_epoch(self, epoch):
        total_loss = 0
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}")
        
        self.optimizer.zero_grad()
        
        for step, batch in enumerate(progress_bar):
            # 1. 데이터 이동 (Student Device)
            batch = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            is_forget = batch.get('is_forget', torch.zeros(batch['input_ids'].size(0), dtype=torch.bool).to(self.device))
            
            # 2. Forward Pass (Student)
            s_outputs = self.student.model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                output_hidden_states=True
            )
            h_student = s_outputs.hidden_states[self.layer_id + 1]
            
            # Forward Pass (Teacher) - Multi-GPU 지원
            ref_device = self.frozen_teacher.device
            t_input_ids = batch['input_ids'].to(ref_device)
            t_attention_mask = batch['attention_mask'].to(ref_device)
            
            with torch.no_grad():
                t_outputs = self.frozen_teacher.model(
                    input_ids=t_input_ids,
                    attention_mask=t_attention_mask,
                    output_hidden_states=True
                )
                h_teacher = t_outputs.hidden_states[self.layer_id + 1].to(self.device)

            # 3. Loss Calculation
            loss_unlearn = torch.tensor(0.0, device=self.device)
            loss_retain = torch.tensor(0.0, device=self.device)
            
            if is_forget.any():
                h_s_forget = h_student[is_forget]
                rand_vec = torch.randn_like(h_s_forget)
                rand_vec = rand_vec / (rand_vec.norm(dim=-1, keepdim=True) + 1e-8)
                
                if self.U_perp is not None:
                    shape_orig = rand_vec.shape
                    rand_flat = rand_vec.view(-1, shape_orig[-1])
                    U_perp_local = self.U_perp.to(rand_flat.device)
                    rand_proj = (rand_flat @ U_perp_local) @ U_perp_local.T
                    rand_vec = rand_proj.view(shape_orig)
                    rand_vec = rand_vec / (rand_vec.norm(dim=-1, keepdim=True) + 1e-8)
                
                target_vec = rand_vec * self.steering_coeff
                loss_unlearn = F.mse_loss(h_s_forget, target_vec)

            if (~is_forget).any():
                h_s_retain = h_student[~is_forget]
                h_t_retain = h_teacher[~is_forget]
                loss_retain = F.mse_loss(h_s_retain, h_t_retain)

            loss_reg = torch.tensor(0.0, device=self.device)
            if self.U_reg is not None and self.lambda_reg > 0:
                for name, param in self.student.model.named_parameters():
                    # requires_grad가 True인 파라미터만 규제 대상 (Freeze된 파라미터 제외)
                    if not param.requires_grad: continue
                    
                    if param.ndim == 2 and param.shape[1] == self.U_reg.shape[0]:
                        init_param = self.initial_params[name].to(param.device)
                        delta = param - init_param
                        U_reg_local = self.U_reg.to(param.device)
                        delta_proj_coeffs = torch.matmul(delta, U_reg_local)
                        delta_par = torch.matmul(delta_proj_coeffs, U_reg_local.T)
                        delta_perp = delta - delta_par
                        loss_reg += delta_perp.pow(2).sum().to(self.device)
            
            # 4. Total Loss & Update
            loss = loss_unlearn + (self.retain_weight * loss_retain) + (self.lambda_reg * loss_reg)
            
            # Loss 정규화
            loss = loss / self.accumulation_steps
            loss.backward()
            
            # 스텝마다 업데이트
            if (step + 1) % self.accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.student.model.parameters(), 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
                if self.scheduler:
                    self.scheduler.step()
            
            current_loss = loss.item() * self.accumulation_steps
            total_loss += current_loss
            avg_loss = total_loss / (step + 1)
            
            progress_bar.set_postfix({
                'Loss': f"{avg_loss:.4f}", 
                'Unl': f"{loss_unlearn.item():.4f}",
                'Ret': f"{loss_retain.item():.4f}",
                'Reg': f"{loss_reg.item():.4f}"
            })
            
            if self.config.USE_WANDB and step % 10 == 0:
                wandb.log({
                    "sspu/total_loss": current_loss,
                    "sspu/unlearn_loss": loss_unlearn.item(),
                    "sspu/retain_loss": loss_retain.item(),
                    "sspu/reg_loss": loss_reg.item()
                })

    def save_checkpoint(self, epoch):
        save_dir = os.path.join(self.config.CHECKPOINT_DIR, "sspu", f"epoch_{epoch+1}")
        self.student.save_pretrained(save_dir)
        print(f"\n💾 SSPU Checkpoint saved to: {save_dir}")