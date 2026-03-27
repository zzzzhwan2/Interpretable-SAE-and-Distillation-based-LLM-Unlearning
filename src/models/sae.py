import torch
import torch.nn as nn
from sae_lens import SAE
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class SAEWrapper(nn.Module):
    # [수정] sae_id 인자 추가 (기본값은 None)
    def __init__(self, device=None, sae_id=None):
        super().__init__()
        self.device = device if device else config.DEVICE
        
        # 인자로 받으면 그거 쓰고, 없으면 config에서 가져오기
        target_sae_id = sae_id if sae_id else config.SAE_ID
        
        print(f"📦 Loading SAE: {target_sae_id}...") # 로그 확인용
        
        loaded = SAE.from_pretrained(
            release=config.SAE_RELEASE,
            sae_id=target_sae_id, # [수정] 변수 사용
            device=str(self.device)
        )
        
        if isinstance(loaded, tuple):
            self.sae = loaded[0]
        else:
            self.sae = loaded
            
        self.sae.eval()
        for param in self.sae.parameters():
            param.requires_grad = False
        
        print(f"   ✓ SAE Loaded. d_sae={self.sae.cfg.d_sae}, d_in={self.sae.cfg.d_in}")

    def encode(self, hidden_states):
        """
        Encode hidden states to SAE features.
        
        Args:
            hidden_states: Can be either:
                - 2D tensor [N, d]: flattened tokens
                - 3D tensor [b, s, d]: batch of sequences
        
        Returns:
            features: Same shape as input but with d_sae instead of d_in
                - 2D input → [N, d_sae]
                - 3D input → [b, s, d_sae]
        """
        # Check input dimensions
        if hidden_states.dim() == 2:
            # Already flattened: [N, d]
            N, d = hidden_states.shape
            if d != self.sae.cfg.d_in:
                raise ValueError(f"Dimension Mismatch: Input {d} != SAE {self.sae.cfg.d_in}")
            
            # Encode directly
            # [수정] torch.no_grad() 제거 - Gradient Flow 확보
            features = self.sae.encode(hidden_states.to(self.device))
            
            return features
            
        elif hidden_states.dim() == 3:
            # Batch of sequences: [b, s, d]
            b, s, d = hidden_states.shape
            if d != self.sae.cfg.d_in:
                raise ValueError(f"Dimension Mismatch: Input {d} != SAE {self.sae.cfg.d_in}")
            
            # Flatten, encode, reshape
            flat_hidden = hidden_states.view(-1, d).to(self.device)
            
            # [수정] torch.no_grad() 제거 - Gradient Flow 확보
            flat_feats = self.sae.encode(flat_hidden)
            
            return flat_feats.view(b, s, -1)
        
        else:
            raise ValueError(f"Expected 2D or 3D input, got {hidden_states.dim()}D with shape {hidden_states.shape}")