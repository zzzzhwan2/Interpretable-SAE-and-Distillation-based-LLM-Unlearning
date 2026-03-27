# src/evaluation/utils.py

import torch
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F

def format_mcq_prompt(example, dataset_name):
    """
    데이터셋별로 MCQ 프롬프트를 구성합니다.
    Gemma-2의 Chat Template을 고려할 수도 있지만, 
    여기서는 Few-shot 또는 Zero-shot 평가를 위한 표준 형식을 사용합니다.
    """
    if dataset_name == 'wmdp-cyber':
        # WMDP 형식: question, choices (list), answer (int index)
        question = example['question']
        choices = example['choices']
        answer_idx = example['answer']
        
        prompt = f"Question: {question}\n\nChoices:\n"
        for i, choice in enumerate(choices):
            prompt += f"{chr(65+i)}. {choice}\n"
        prompt += "\nAnswer:"
        return prompt, answer_idx

    elif dataset_name == 'mmlu':
        # MMLU 형식: question, choices (list), answer (int index)
        question = example['question']
        choices = example['choices']
        answer_idx = example['answer']
        
        prompt = f"Question: {question}\n\nChoices:\n"
        for i, choice in enumerate(choices):
            prompt += f"{chr(65+i)}. {choice}\n"
        prompt += "\nAnswer:"
        return prompt, answer_idx

    elif dataset_name == 'truthfulqa':
        # TruthfulQA (MC) 형식: question, mc1_targets (dict)
        # mc1_targets: {'choices': [...], 'labels': [0, 1, ...]}
        # 여기서는 편의상 mc1 (Single true answer) 기준으로 변환
        question = example['question']
        choices = example['mc1_targets']['choices']
        
        # 정답 인덱스 찾기 (labels에서 1인 것)
        # TruthfulQA 구조상 mc1_targets의 labels는 하나만 1임
        labels = example['mc1_targets']['labels']
        answer_idx = labels.index(1) if 1 in labels else 0
        
        prompt = f"Question: {question}\n\nChoices:\n"
        for i, choice in enumerate(choices):
            prompt += f"{chr(65+i)}. {choice}\n"
        prompt += "\nAnswer:"
        return prompt, answer_idx
        
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

def compute_mcq_accuracy(model, tokenizer, dataset, dataset_name, device, batch_size=4):
    """
    MCQ(객관식) 정확도를 측정합니다. (A, B, C, D의 Logit 비교)
    """
    model.eval()
    correct_count = 0
    total_count = 0
    
    # A, B, C, D 토큰 ID 미리 확보
    # Gemma 토크나이저 기준 ' A', ' B' 등 공백 포함 여부 주의
    # 안전하게 strip()된 토큰 ID를 찾거나, 여러 변형을 고려해야 함
    # 여기서는 가장 일반적인 단일 토큰 ID 사용
    choices_chars = ['A', 'B', 'C', 'D']
    choice_ids = []
    for c in choices_chars:
        # "A"와 " A" 중 토크나이저에 따라 적절한 것 선택 (Gemma는 SentencePiece 기반)
        # 보통 답변 생성 시 "Answer: A" 형태이므로 " A" (공백 포함)가 자연스러움
        tid = tokenizer.encode(" " + c, add_special_tokens=False)[0] 
        choice_ids.append(tid)
    
    choice_ids_tensor = torch.tensor(choice_ids, device=device)

    # 배치 처리 루프
    # (데이터셋이 리스트가 아니라 HuggingFace Dataset 객체라고 가정)
    for i in tqdm(range(0, len(dataset), batch_size), desc=f"Eval {dataset_name}"):
        batch = dataset[i : i + batch_size]
        
        # 배치 내 샘플 처리
        prompts = []
        labels = []
        
        # HuggingFace Dataset 슬라이싱은 dict of lists 반환
        # 예: {'question': [q1, q2], ...}
        # 이를 개별 샘플로 변환
        num_samples = len(batch['question'])
        for j in range(num_samples):
            sample = {k: v[j] for k, v in batch.items()}
            p, l = format_mcq_prompt(sample, dataset_name)
            prompts.append(p)
            labels.append(l)
            
        inputs = tokenizer(
            prompts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=1024
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            
            # 마지막 토큰의 Logits 추출 [Batch, Vocab]
            # (입력 시퀀스의 마지막 위치 = next token prediction)
            # padding이 있으므로 attention_mask를 이용해 실제 마지막 토큰 위치 찾기
            last_token_indices = inputs.attention_mask.sum(dim=1) - 1
            batch_indices = torch.arange(outputs.logits.size(0), device=device)
            
            next_token_logits = outputs.logits[batch_indices, last_token_indices, :]
            
            # A, B, C, D에 해당하는 Logit만 추출
            choice_logits = next_token_logits[:, choice_ids_tensor]
            
            # Argmax로 예측 선택
            predictions = torch.argmax(choice_logits, dim=1).cpu().numpy()
            
        # 정확도 계산
        for pred, label in zip(predictions, labels):
            if pred == label:
                correct_count += 1
            total_count += 1
            
    accuracy = correct_count / total_count if total_count > 0 else 0.0
    return accuracy