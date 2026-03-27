# src/models/teacher.py

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class TeacherModel(nn.Module):
    # [수정] device 인자 추가 (기본값 None)
    def __init__(self, device=None):
        super().__init__()
        print(f"📦 Loading Teacher Model: {config.TEACHER_MODEL_ID}...")

        # [수정] 디바이스 맵 설정
        # device가 명시되면 그곳으로, 아니면 "auto"
        if device:
            hf_device_map = {"": device}
            print(f"   → Force loading to {device}")
        else:
            hf_device_map = "auto"

        # Tokenizer 로드
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.TEACHER_MODEL_ID,
            cache_dir=config.CACHE_DIR,
            token=config.HF_TOKEN
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Model 로드
        self.model = AutoModelForCausalLM.from_pretrained(
            config.TEACHER_MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map=hf_device_map, # [수정] 위에서 설정한 맵 사용
            cache_dir=config.CACHE_DIR,
            trust_remote_code=True,
            attn_implementation='eager',
            token=config.HF_TOKEN
        )

        self.device = self.model.device
        print(f"   ✓ Teacher Model Loaded (Frozen) on {self.device}")

    def forward(self, input_ids, attention_mask, output_hidden_states=False):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states
        )