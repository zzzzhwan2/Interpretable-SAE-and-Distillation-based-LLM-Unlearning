# src/training/trainer.py

import os
import torch
import torch.nn as nn
import wandb
from tqdm import tqdm
from .losses import UnlearningLoss

class UnlearningTrainer:
    def __init__(self, student, sae, train_loader, config, optimizer, scheduler=None, forget_indices=None, teacher=None):
        self.student = student
        self.sae = sae
        self.teacher = teacher
        self.loader = train_loader
        self.config = config
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = student.device
        self.forget_indices = forget_indices
        self.retain_indices = None 
        self.accumulation_steps = getattr(config, 'gradient_accumulation_steps', 4)
        
        # [수정 1] Gradient Checkpointing 사용 시 Input Grad 활성화
        if getattr(config, 'USE_GRADIENT_CHECKPOINTING', False):
            print("🔧 Enabling input gradients for Gradient Checkpointing...")
            self.student.model.enable_input_require_grads()
            self.student.model.gradient_checkpointing_enable()

        # Needs Reference
        # [수정 포인트] RMU도 Teacher Model(Reference)이 필요하므로 리스트에 추가해야 합니다.
        self.needs_ref = config.METHOD in ['IDU', 'NPO', 'UNDIAL', 'GA', 'RMU']
        
        # Teacher Load
        self.is_cached_dataset = (type(train_loader.dataset).__name__ == 'CachedDataset')
        if self.needs_ref and self.teacher is None and not self.is_cached_dataset:
            from src.models import TeacherModel
            self.teacher = TeacherModel()
        
        # IDU Feature Load
        self.forget_stats = None
        if config.METHOD == 'IDU':
            feat_filename = f"forget_features_{config.METHOD}.pt"
            feat_path = os.path.join(config.ANALYSIS_DIR, feat_filename)
            if os.path.exists(feat_path):
                data = torch.load(feat_path)
                self.forget_indices = data['indices'].to(self.device)
                if 'retain_indices' in data:
                    self.retain_indices = data['retain_indices'].to(self.device)
                if 'stats' in data: 
                    self.forget_stats = data['stats'].to(self.device)
            else:
                print(f"⚠️ Warning: Feature file not found at {feat_path}")
        
        self.loss_fn = UnlearningLoss(config.METHOD, config, forget_stats=self.forget_stats)
        if config.USE_WANDB: 
            wandb.init(project="IDU_Project", name=f"{config.METHOD}_{config.EXP_NAME}")

    def train(self, start_epoch=0):
        print(f"\n🚀 Training {self.config.METHOD} (Accum: {self.accumulation_steps})...")
        self.student.train()
        if self.teacher is not None: self.teacher.eval()
        
        for epoch in range(start_epoch, self.config.NUM_EPOCHS):
            self.train_epoch(epoch)
            self.save_checkpoint(epoch)

    def train_epoch(self, epoch):
        total_loss = 0
        pbar = tqdm(self.loader, desc=f"Epoch {epoch+1}")
        
        # 로깅 누적 변수
        loss_components_sum = {
            'forget_logit': 0.0, 'forget_feature': 0.0, 'forget_total': 0.0,
            'retain_logit': 0.0, 'retain_feature': 0.0, 'retain_total': 0.0,
            'k_val_mean': 0.0, 'k_val_max': 0.0,
            'cos_sim_forget_mean': 0.0, 'cos_sim_retain_mean': 0.0,
        }
        log_count = 0
        
        self.optimizer.zero_grad()
        
        for step, batch in enumerate(pbar):
            batch = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            
            # =========================================================
            # 1. Student Forward
            # =========================================================
            # RMU, IDU는 Hidden State가 필요함
            need_hidden = (self.config.METHOD in ['IDU', 'RMU'])
            
            out = self.student.model(
                batch['input_ids'], 
                attention_mask=batch['attention_mask'], 
                output_hidden_states=need_hidden
            )
            s_logits = out.logits
            s_forget_feats, s_retain_feats = None, None
            
            if need_hidden:
                hid = out.hidden_states[self.config.SAE_LAYER_IDX + 1]
                
                # [수정 2] IDU일 때만 SAE 인코딩 수행 (RMU는 건너뜀)
                if self.config.METHOD == 'IDU':
                    sae_device = self.sae.device if hasattr(self.sae, 'device') else next(self.sae.parameters()).device
                    hid_on_sae = hid.to(sae_device)
                    full_feats = self.sae.encode(hid_on_sae)
                    
                    if self.forget_indices is not None:
                        f_idx = self.forget_indices.to(sae_device)
                        s_forget_feats = torch.index_select(full_feats, 2, f_idx).to(self.device)
                    
                    if self.retain_indices is not None:
                        r_idx = self.retain_indices.to(sae_device)
                        s_retain_feats = torch.index_select(full_feats, 2, r_idx).to(self.device)
                
                # [수정 3] RMU는 원본 Hidden State 사용
                elif self.config.METHOD == 'RMU':
                    s_forget_feats = hid

            # =========================================================
            # 2. Teacher Forward
            # =========================================================
            ref_logits, ref_forget_feats, ref_retain_feats = None, None, None
            
            if self.needs_ref:
                # Cache된 Logits이 없으면 계산
                if batch.get('teacher_logits') is None:
                    if self.teacher is not None:
                        t_batch = {k: v.to(self.teacher.device) for k, v in batch.items()}
                        with torch.no_grad():
                            t_out = self.teacher.forward(
                                t_batch['input_ids'], 
                                t_batch['attention_mask'], 
                                output_hidden_states=need_hidden
                            )
                            ref_logits = t_out.logits.to(self.device)
                            
                            # IDU일 경우 Teacher Feature 추출
                            if need_hidden and self.config.METHOD == 'IDU':
                                t_hid = t_out.hidden_states[self.config.SAE_LAYER_IDX + 1]
                                t_full_feats = self.sae.encode(t_hid.to(self.sae.device))
                                
                                if self.forget_indices is not None:
                                    f_idx = self.forget_indices.to(self.sae.device)
                                    ref_forget_feats = torch.index_select(t_full_feats, 2, f_idx).to(self.device)
                                if self.retain_indices is not None:
                                    r_idx = self.retain_indices.to(self.sae.device)
                                    ref_retain_feats = torch.index_select(t_full_feats, 2, r_idx).to(self.device)
                else:
                    # Cache된 값 사용
                    ref_logits = batch.get('teacher_logits')
                    ref_forget_feats = batch.get('teacher_features')

            # =========================================================
            # 3. Loss Calculation
            # =========================================================
            loss, loss_dict = self.loss_fn(
                student_logits=s_logits, batch=batch, student_features=s_forget_feats,
                ref_logits=ref_logits, ref_features=ref_forget_feats,
                student_retain_features=s_retain_feats, ref_retain_features=ref_retain_feats
            )
            
            loss = loss / self.accumulation_steps
            
            # [안전 장치] Loss에 Gradient가 없는 경우 Backward 스킵 (매우 드물게 발생)
            if loss.requires_grad:
                loss.backward()
            else:
                # RMU 등에서 Retain 데이터만 있고 Teacher가 없으면 발생할 수 있음 (위 수정으로 해결됨)
                pass 
            
            if (step + 1) % self.accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.student.model.parameters(), 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
                if self.scheduler: self.scheduler.step()
            
            current_loss = loss.item() * self.accumulation_steps
            total_loss += current_loss
            
            # =========================================================
            # 4. Logging
            # =========================================================
            # 누적
            for key in loss_components_sum.keys():
                if key in loss_dict and loss_dict[key] is not None:
                    loss_components_sum[key] += loss_dict[key]
            log_count += 1

            # 표시
            k_val = loss_dict.get('k_val_mean', 0.0)
            f_logit = loss_dict.get('forget_logit', 0.0)
            r_logit = loss_dict.get('retain_logit', 0.0)
            
            pbar.set_postfix({
                "Loss": f"{current_loss:.4f}",
                "F_Lgt": f"{f_logit:.4f}",
                "R_Lgt": f"{r_logit:.4f}"
            })
            
            if step % 10 == 0:
                 print(f"\n[Step {step}] Total: {current_loss:.4f} | "
                       f"F-Logit: {f_logit:.4f} | F-Feat: {loss_dict.get('forget_feature', 0.0):.4f} | R-Logit: {r_logit:.4f}")
                 if self.config.METHOD == 'IDU':
                     print(f"  -> K-mean: {k_val:.3f}, K-max: {loss_dict.get('k_val_max', 0.0):.3f}")

            if self.config.USE_WANDB and step % 10 == 0: 
                wandb.log(loss_dict)

    def save_checkpoint(self, epoch):
        path = os.path.join(self.config.CHECKPOINT_DIR, self.config.METHOD.lower(), f"epoch_{epoch+1}")
        self.student.save_pretrained(path)
        print(f"💾 Checkpoint saved: {path}")