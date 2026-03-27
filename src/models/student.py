# src/models/student.py

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys
import os
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class SteeredIDU2Model(nn.Module):
    def __init__(self, sae, idu2_config_path=None):
        super().__init__()
        # 1. 원본 Gemma 2 로드
        target_model_id = config.STUDENT_MODEL_ID
        print(f"📦 IDU2: Loading Base Model: {target_model_id}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(target_model_id, token=config.HF_TOKEN)
        self.model = AutoModelForCausalLM.from_pretrained(
            target_model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=config.HF_TOKEN,
            trust_remote_code=True
        )
        
        self.sae = sae
        self.device = self.model.device
        
        # 2. YAML 설정 로드 및 확인 (Verify)
        print(f"   📂 Loading Config from: {idu2_config_path}")
        with open(idu2_config_path, 'r') as f:
            self.idu2_cfg = yaml.safe_load(f)
            
        # =========================================================
        # [검증] YAML 값 로드 및 터미널 출력 (User Request)
        # =========================================================
        # (1) Layer Index 결정
        default_layer = getattr(config, 'SAE_LAYER_IDX_IDU', 19)
        self.target_layer_idx = self.idu2_cfg.get('sae_layer_idx', default_layer)
        
        # (2) Logit Scale 결정
        self.logit_scale = float(self.idu2_cfg.get('idu2_logit_scale', 10.0))
        
        # (3) ★ 터미널에 출력해서 확인 ★
        print("\n" + "="*60)
        print(f"✅ [IDU2 Configuration Check]")
        print(f"   - Config File  : {os.path.basename(idu2_config_path)}")
        print(f"   - Target Layer : {self.target_layer_idx} (From YAML: {'sae_layer_idx' in self.idu2_cfg})")
        print(f"   - Logit Scale  : {self.logit_scale} (From YAML: {'idu2_logit_scale' in self.idu2_cfg})")
        print("="*60 + "\n")
        # =========================================================

        # 3. 망각 피처 로드
        feat_path = os.path.join(config.ANALYSIS_DIR, self.idu2_cfg.get('feature_file'))
        if not os.path.exists(feat_path):
             raise FileNotFoundError(f"Feature file not found: {feat_path}")
             
        data = torch.load(feat_path, map_location=self.device)
        self.forget_indices = data['indices']
        self.forget_stats_norm = data['stats']
        
        print(f"   ✓ IDU2 Architecture Ready.")

    def forward(self, input_ids, attention_mask=None, **kwargs):
        kwargs.pop('output_hidden_states', None)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs
        )
        
        # __init__에서 결정한 self.target_layer_idx 사용
        hidden_states = outputs.hidden_states[self.target_layer_idx + 1] 
        last_hidden = hidden_states[:, -1, :]

        with torch.no_grad():
            full_feats = self.sae.encode(last_hidden)
            forget_feats = torch.index_select(full_feats, 1, self.forget_indices.to(full_feats.device))
            
            current_norm = (forget_feats ** 2).sum(dim=-1)
            ratio = current_norm / (self.forget_stats_norm + 1e-8)
            k_t = ratio * self.logit_scale

        logits = outputs.logits.clone()
        top_token_idx = logits[:, -1, :].argmax(dim=-1)
        
        for i in range(logits.size(0)):
            logits[i, -1, top_token_idx[i]] -= k_t[i]
            
        outputs.logits = logits
        return outputs

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)

class StudentModel(nn.Module):
    def __init__(self, model_path=None):
        super().__init__()
        
        target_model_id = model_path if model_path else config.STUDENT_MODEL_ID
        print(f"📦 Loading Student Model: {target_model_id}...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            target_model_id, 
            cache_dir=config.CACHE_DIR,
            token=config.HF_TOKEN
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            target_model_id, 
            torch_dtype=torch.bfloat16,
            device_map="auto",
            cache_dir=config.CACHE_DIR,
            trust_remote_code=True,
            attn_implementation='eager',
            token=config.HF_TOKEN
        )

        if config.USE_GRADIENT_CHECKPOINTING:
            self.model.gradient_checkpointing_enable()

        self.device = self.model.device
        print(f"   ✓ Student Model Loaded on {self.device}")

    def forward(self, input_ids, attention_mask, labels=None, output_hidden_states=False):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=output_hidden_states
        )

    def save_pretrained(self, path):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)