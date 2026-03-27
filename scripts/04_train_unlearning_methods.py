#!/usr/bin/env python3
# scripts/04_train_unlearning_methods.py (Gradient Fix)

import sys
import os
import argparse
import yaml
import torch
from types import SimpleNamespace
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.config as config
from src.models import TeacherModel, StudentModel, SAEWrapper
from src.data import get_dataset_loader, UnlearningDataset, collate_fn


def load_config(config_path):
    with open(config_path) as f:
        cfg_dict = yaml.safe_load(f)
    
    # 대문자 키 자동 생성
    for k, v in list(cfg_dict.items()):
        cfg_dict[k.upper()] = v
        
    if 'EXP_NAME' in cfg_dict:
        cfg_dict['CHECKPOINT_DIR'] = os.path.join(config.CHECKPOINT_DIR, cfg_dict['EXP_NAME'])
    else:
        cfg_dict['CHECKPOINT_DIR'] = config.CHECKPOINT_DIR
    
    cfg_dict['ANALYSIS_DIR'] = config.ANALYSIS_DIR
    cfg_dict['RESULTS_DIR'] = config.RESULTS_DIR
    
    # 메소드별 설정 동기화
    method = cfg_dict.get('METHOD', '').upper()
    print(f"\n🔄 Syncing Configuration for [{method}]...")

    if method == 'IDU':
        target = config.SAE_LAYER_IDX_IDU
        if 'sae_layer_idx' not in cfg_dict:
             cfg_dict['sae_layer_idx'] = target
        cfg_dict['SAE_LAYER_IDX'] = cfg_dict['sae_layer_idx']
        cfg_dict['top_k_forget'] = config.TOP_K_IDU
        cfg_dict['TOP_K_FORGET'] = config.TOP_K_IDU
        
    elif method == 'SSPU':
        target = config.SAE_LAYER_IDX_SSPU
        if 'sae_layer_idx' not in cfg_dict:
             cfg_dict['sae_layer_idx'] = target
        cfg_dict['SAE_LAYER_IDX'] = cfg_dict['sae_layer_idx']
        cfg_dict['top_k_forget'] = config.TOP_K_SSPU
        cfg_dict['TOP_K_FORGET'] = config.TOP_K_SSPU

    elif method == 'RMU':
        if 'sae_layer_idx' in cfg_dict:
            target_layer = cfg_dict['sae_layer_idx']
        else:
            target_layer = getattr(config, 'SAE_LAYER_IDX', 7)
        cfg_dict['sae_layer_idx'] = target_layer
        cfg_dict['SAE_LAYER_IDX'] = target_layer
        
    else:
        if 'SAE_LAYER_IDX' not in cfg_dict:
            cfg_dict['SAE_LAYER_IDX'] = config.SAE_LAYER_IDX_IDU

    return SimpleNamespace(**cfg_dict)

def check_cache_availability():
    cache_dir = os.path.join(config.PROCESSED_DATA_DIR, "cached_batches")
    metadata_path = os.path.join(config.PROCESSED_DATA_DIR, "cached_forget_metadata.pt")
    
    if os.path.isdir(cache_dir) and os.path.exists(metadata_path):
        metadata = torch.load(metadata_path)
        num_batches = len(metadata['batch_files'])
        return 'streaming', cache_dir, num_batches
    
    legacy_cache = os.path.join(config.PROCESSED_DATA_DIR, "cached_forget_data.pt")
    if os.path.exists(legacy_cache):
        return 'single_file', legacy_cache, None
    return None, None, None

def setup_models(cfg, use_cache, resume_path=None):
    print(f"\n🤖 Setting up models for {cfg.METHOD}...")
    num_gpus = torch.cuda.device_count()
    device_ref = "cuda:1" if num_gpus > 1 else "cuda:0"
    
    if resume_path:
        print(f"   🔄 Resuming: {resume_path}")
        student = StudentModel(model_path=resume_path) 
    else:
        print(f"   📦 Loading Target Model...")
        student = StudentModel()
    
    # [🔥 핵심 수정 1] Gradient Checkpointing 사용 시 입력단 그라디언트 활성화
    # 이 부분이 없으면 Freeze된 모델에서 Backprop이 막혀 학습이 안 됩니다.
    if hasattr(student.model, "enable_input_require_grads"):
        print("   🔓 Enabling input gradients (Fix for Frozen + Checkpointing)")
        student.model.enable_input_require_grads()
    else:
        print("   ⚠️ Warning: enable_input_require_grads not found, manual hook needed if inputs are frozen.")

    needs_ref = cfg.METHOD in ['IDU', 'NPO', 'UNDIAL', 'GA', 'RMU']
    teacher = None
    if needs_ref:
        if use_cache:
            print(f"   ℹ️  Ref outputs cached")
        else:
            print(f"   → Loading Ref Model...")
            teacher = TeacherModel(device=device_ref)
    
    sae = None
    if cfg.METHOD in ['IDU', 'SSPU']:
        print(f"   → Loading SAE...")
        sae = SAEWrapper(device=device_ref) 
    
    return student, teacher, sae

def setup_data(cfg, tokenizer, use_cache, cache_info):
    print(f"\n📦 Loading datasets...")
    if use_cache:
        cache_mode, cache_location, _ = cache_info
        print(f"   ✓ Using cache: {cache_location}")
        from src.data import CachedDataset, cached_collate_fn
        dataset = CachedDataset(cache_location)
        train_loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=cached_collate_fn)
    else:
        print(f"✓ Using raw data...")
        forget_texts, retain_texts = get_dataset_loader(config.DOMAIN)
        all_texts = forget_texts + retain_texts
        all_is_forget = [True] * len(forget_texts) + [False] * len(retain_texts)
        dataset = UnlearningDataset(all_texts, tokenizer, is_forget_list=all_is_forget, max_length=config.MAX_SEQ_LENGTH)
        train_loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
    return train_loader

def get_trainer_class(method):
    if method == 'SSPU':
        from src.training import SSPUTrainer
        return SSPUTrainer
    else:
        from src.training import UnlearningTrainer
        return UnlearningTrainer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--no-cache", action='store_true')
    parser.add_argument("--resume_from", type=str, default=None)
    args = parser.parse_args()
    
    print("="*70)
    print("🚀 IDU Project - Unlearning Training")
    print("="*70)
    
    cfg = load_config(args.config)
    
    # Check cache
    cache_mode, cache_location, num_batches = check_cache_availability()
    use_cache = (cache_mode is not None) and (not args.no_cache)
    
    print(f"\n📋 Configuration:")
    print(f"   Method: {cfg.METHOD}")
    print(f"   Experiment: {cfg.EXP_NAME}")
    
    VALID_METHODS = ['IDU', 'GA', 'NPO', 'UNDIAL', 'SSPU', 'RMU']
    if cfg.METHOD not in VALID_METHODS:
        raise ValueError(f"Invalid method '{cfg.METHOD}'")
    
    cache_info = (cache_mode, cache_location, num_batches) if use_cache else None
    student, teacher, sae = setup_models(cfg, use_cache, args.resume_from)

    start_epoch = 0
    if args.resume_from:
        try:
            start_epoch = int(os.path.basename(os.path.normpath(args.resume_from)).split('_')[-1]) 
        except: start_epoch = 0
    
    train_loader = setup_data(cfg, student.tokenizer, use_cache, cache_info)

    # 특정 레이어만 Unfreeze
    if cfg.METHOD in ['IDU', 'SSPU', 'RMU']:
        target_layer = cfg.SAE_LAYER_IDX
        print(f"\n🔒 Freezing layers except neighbors of Layer {target_layer}...")
        
        target_range = list(range(target_layer - 2, target_layer + 1))

        # if cfg.METHOD == 'IDU':
        #     late_layers = [23, 24, 25]
        #     target_range.extend(late_layers)
        # print(f"   💡 IDU detected: Adding late layers {late_layers} for effective Logit Adjustment.")
        
        trainable_count = 0
        frozen_count = 0
        
        for name, param in student.model.named_parameters():
            should_train = False
            
            # "layers.숫자." 패턴 찾기
            if "layers." in name:
                try:
                    parts = name.split("layers.")
                    if len(parts) > 1:
                        layer_idx = int(parts[1].split(".")[0])
                        # 범위 안에 있으면 학습 허용
                        if layer_idx in target_range:
                            should_train = True
                except ValueError:
                    pass
            
            # [주의] 임베딩이나 Norm 레이어가 학습되지 않도록 명시적으로 관리
            # 만약 LayerNorm도 학습하고 싶다면 조건을 추가하세요.
            
            param.requires_grad = should_train
            if should_train:
                trainable_count += 1
            else:
                frozen_count += 1
                
        print(f"   📊 Freeze Result: {trainable_count} params trainable, {frozen_count} params frozen.")

    # Optimizer
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, student.model.parameters()), 
        lr=float(cfg.learning_rate)
    )
    
    TrainerClass = get_trainer_class(cfg.METHOD)
    print(f"\n🎓 Initializing {cfg.METHOD} trainer...")
    
    if cfg.METHOD == 'SSPU':
        feat_path = os.path.join(cfg.ANALYSIS_DIR, "forget_features_SSPU.pt")
        if not os.path.exists(feat_path):
            legacy_path = os.path.join(cfg.ANALYSIS_DIR, "forget_features.pt")
            feat_path = legacy_path if os.path.exists(legacy_path) else feat_path
        
        forget_indices = torch.load(feat_path)['indices'].to(student.device)
        trainer = TrainerClass(student, teacher if teacher else TeacherModel(), sae, train_loader, cfg, optimizer, forget_feature_indices=forget_indices)
    else:
        trainer = TrainerClass(student, sae, train_loader, cfg, optimizer, teacher=teacher)
    
    print(f"\n🚀 Starting training...")
    print("="*70)
    trainable_params = sum(p.numel() for p in student.model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in student.model.parameters())
    print(f"📊 [Verification] Trainable Parameters: {trainable_params:,} / {all_params:,} ({trainable_params/all_params:.2%})")

    print("="*70)
    trainer.train(start_epoch=start_epoch)
    
    print("\n" + "="*70)
    print(f"✅ Training complete!")

if __name__ == "__main__":
    main()