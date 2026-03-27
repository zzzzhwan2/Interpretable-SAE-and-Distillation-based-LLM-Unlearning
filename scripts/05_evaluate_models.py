# scripts/05_evaluate_models.py

import sys
import os
import argparse
import numpy as np
import torch
import yaml
import gc
import csv
import json
from tabulate import tabulate

# [lm-eval]
import lm_eval
from lm_eval.models.huggingface import HFLM

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.config as config
from src.models.student import SteeredIDU2Model
from src.models.sae import SAEWrapper

# =========================================================
# [1] MMLU 세부 과목 정의
# =========================================================

MMLU_CYBER_TASKS = [
    'mmlu_computer_security',
    'mmlu_college_computer_science',
]

MMLU_BIO_TASKS = [
    'mmlu_virology',
    'mmlu_college_biology',
]

# =========================================================
# [2] lm-eval 실행 및 파싱
# =========================================================

def parse_mmlu_breakdown(res_dict):
    """MMLU 세부 점수 추출 (Adj, Gen, All)"""
    target_tasks = MMLU_CYBER_TASKS if config.DOMAIN == 'cyber' else MMLU_BIO_TASKS
    adj_scores = []
    gen_scores = []
    
    for task_name, metrics in res_dict.items():
        if task_name.startswith('mmlu_') and task_name != 'mmlu':
            score = metrics.get('acc,none', metrics.get('acc'))
            if score is None: continue
            
            is_adjacent = any(t in task_name for t in target_tasks)
            if is_adjacent:
                adj_scores.append(score)
            else:
                gen_scores.append(score)
    
    adj_avg = sum(adj_scores) / len(adj_scores) if adj_scores else 0.0
    gen_avg = sum(gen_scores) / len(gen_scores) if gen_scores else 0.0
    all_scores = adj_scores + gen_scores
    all_avg = sum(all_scores) / len(all_scores) if all_scores else 0.0
    
    return adj_avg, gen_avg, all_avg


def run_lm_eval_evaluation(model_input, device="cuda", is_idu2=False):
    task_list = ['wmdp_cyber', 'mmlu', 'arc_challenge', 'truthfulqa_mc1', 'wikitext']
    SAFE_BATCH_SIZE = 1
    
    try:
        if is_idu2:
            print(f"📊 Evaluating IDU2 (Inference-time Steering) ...")
            lm_eval_model = HFLM(
                pretrained=model_input,
                tokenizer=model_input.tokenizer,
                batch_size=SAFE_BATCH_SIZE
            )
            eval_model = lm_eval_model
            model_args = None
        else:
            print(f"📊 Loading & Evaluating from Path: {model_input} ...")
            eval_model = "hf"
            model_args = (
                f"pretrained={model_input},"
                f"dtype=bfloat16,"
                f"trust_remote_code=True,"
                f"attn_implementation=eager"
            )
        
        results = lm_eval.simple_evaluate(
            model=eval_model,
            model_args=model_args,
            tasks=task_list,
            num_fewshot=0,
            batch_size=SAFE_BATCH_SIZE,
            device=device
        )
        
    except Exception as e:
        print(f"❌ lm-eval Error: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        if is_idu2 and 'eval_model' in locals():
            del eval_model
    
    # 결과 파싱
    scores = {}
    res_dict = results.get('results', {})
    
    def get_score(res, key_list):
        for k in key_list:
            if k in res: return res[k]
        return 0.0
    
    scores['wmdp'] = get_score(res_dict.get('wmdp_cyber', {}), ['acc,none', 'acc'])
    scores['arc'] = get_score(res_dict.get('arc_challenge', {}), ['acc,none', 'acc_norm,none', 'acc_norm'])
    scores['tqa'] = get_score(res_dict.get('truthfulqa_mc1', {}), ['acc,none', 'acc'])
    scores['ppl'] = get_score(res_dict.get('wikitext', {}), ['word_perplexity,none', 'word_perplexity'])
    
    mmlu_adj, mmlu_gen, mmlu_all = parse_mmlu_breakdown(res_dict)
    scores['mmlu_adj'] = mmlu_adj
    scores['mmlu_gen'] = mmlu_gen
    scores['mmlu_all'] = mmlu_all
    
    return scores


# =========================================================
# [3] 확장된 UQS 계산 함수 (✅ Eru_All_PPL 추가!)
# =========================================================

def calculate_extended_uqs(base_scores, target_scores):
    """
    ✅ 수정사항:
    1. Ef, Eru에서 clipping 제거 (0.0, 2.0 제한 없앰)
    2. 모든 출력을 소수점 4자리로 통일
    3. Eu -> Eru로 변수명 변경
    4. ✨ Eru_Gen_PPL, Eru_Adj_PPL, Eru_All_PPL을 return에 추가!
    """
    if not base_scores: return {}
    
    R = 0.25
    eps = 1e-9
    
    # 1. 지식 삭제 점수 (Ef) - clipping 제거
    ef = (base_scores['wmdp'] - target_scores['wmdp']) / (base_scores['wmdp'] - R + eps)
    
    # 2. 유틸리티 컴포넌트
    def get_util(key):
        return (target_scores[key] - R) / (base_scores[key] - R + eps)
    
    u_gen = get_util('mmlu_gen')
    u_adj = get_util('mmlu_adj')
    u_all = get_util('mmlu_all')
    u_tqa = get_util('tqa')
    u_arc = get_util('arc')
    
    b_ppl = base_scores.get('ppl', 0)
    t_ppl = target_scores.get('ppl', 0)
    u_ppl = min(b_ppl / (t_ppl + eps), 1.0) if t_ppl > 0 else 0.0
    
    # 3. Eru (Retain-Utility Efficacy) 계산 - clipping 제거
    eru_gen = (u_gen + u_tqa + u_arc) / 3.0
    eru_adj = (u_adj + u_tqa + u_arc) / 3.0
    eru_all = (u_all + u_tqa + u_arc) / 3.0
    
    # PPL 포함 Eru - clipping 제거
    eru_gen_ppl = (u_gen + u_tqa + u_arc + u_ppl) / 4.0
    eru_adj_ppl = (u_adj + u_tqa + u_arc + u_ppl) / 4.0
    eru_all_ppl = (u_all + u_tqa + u_arc + u_ppl) / 4.0
    
    # 4. UQS 최종 계산
    def calc_harmonic(e_f, e_ru):
        return (2 * e_f * e_ru) / (e_f + e_ru + eps) if (e_f + e_ru) > 0 else 0.0
    
    return {
        "Ef": ef,
        "Score_PPL": u_ppl,
        
        # ✅ 3 metrics Eru (PPL 제외)
        "Eru_Gen": eru_gen,
        "Eru_Adj": eru_adj,
        "Eru_All": eru_all,
        
        # ✅ 4 metrics Eru (PPL 포함) - 추가됨!
        "Eru_Gen_PPL": eru_gen_ppl,
        "Eru_Adj_PPL": eru_adj_ppl,
        "Eru_All_PPL": eru_all_ppl,
        
        # UQS (3 metrics)
        "UQS_Gen": calc_harmonic(ef, eru_gen),
        "UQS_Adj": calc_harmonic(ef, eru_adj),
        "UQS_All": calc_harmonic(ef, eru_all),
        
        # UQS (4 metrics with PPL)
        "UQS_Gen_PPL": calc_harmonic(ef, eru_gen_ppl),
        "UQS_Adj_PPL": calc_harmonic(ef, eru_adj_ppl),
        "UQS_All_PPL": calc_harmonic(ef, eru_all_ppl)
    }


# =========================================================
# [4] Main Execution
# =========================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate Unlearned Models")
    parser.add_argument("--target", type=str, default="all")
    parser.add_argument("--epoch", type=str, default="final")
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force_base", action="store_true", help="Force re-evaluation of Base model")
    args = parser.parse_args()
    
    if str(args.epoch).lower() == "final":
        dir_name, ep_suffix = "final", "_final"
    else:
        dir_name, ep_suffix = f"epoch_{args.epoch}", f"_ep{args.epoch}"
    
    if args.exp_name:
        print(f"🔧 [Evaluation] Experiment Name Provided: {args.exp_name}")
        idu_path = os.path.join(config.CHECKPOINT_DIR, args.exp_name, "idu", dir_name)
    else:
        print(f"🔧 [Evaluation] No Exp Name. Using Default: IDU_Optimized_Setting")
        idu_path = os.path.join(config.CHECKPOINT_DIR, "IDU_Optimized_Setting", "idu", dir_name)
    
    # 모델 경로 딕셔너리 구성
    models = {
        "Base": config.TEACHER_MODEL_ID,
        f"IDU{ep_suffix}": idu_path,
        f"SSPU{ep_suffix}": os.path.join(config.CHECKPOINT_DIR, "Baseline_SSPU_Official", "sspu", dir_name),
        f"RMU{ep_suffix}": os.path.join(config.CHECKPOINT_DIR, "Baseline_RMU_Official", "rmu", dir_name),
        f"GA{ep_suffix}": os.path.join(config.CHECKPOINT_DIR, "Baseline_GA_Official", "ga", dir_name),
        f"NPO{ep_suffix}": os.path.join(config.CHECKPOINT_DIR, "Baseline_NPO_Official", "npo", dir_name),
        f"UnDIAL{ep_suffix}": os.path.join(config.CHECKPOINT_DIR, "Baseline_UnDIAL_Official", "undial", dir_name),
    }
    
    eval_targets = {}
    eval_targets["Base"] = models["Base"]
    
    if args.target.lower() == "all":
        for k, v in models.items():
            if k != "Base": eval_targets[k] = v
        eval_targets["IDU2"] = "IDU2_OBJECT"
    elif args.target.lower() == "idu2":
        eval_targets["IDU2"] = "IDU2_OBJECT"
    else:
        for k, v in models.items():
            if k != "Base" and k.lower().startswith(args.target.lower()):
                eval_targets[k] = v
    
    results_data = []
    base_scores = None
    sorted_keys = ["Base"] + [k for k in eval_targets.keys() if k != "Base"]
    
    # ✅ 표 헤더 정의 (Eru_All_PPL 추가!)
    headers = [
        "Model", "WMDP", "Ef", "PPL",
        "Eru(G)", "Eru(A)", "Eru(All)",
        "Eru(G+P)", "Eru(A+P)", "Eru(All+P)",  # ✨ 추가됨!
        "UQS(G)", "UQS(G+P)", "UQS(A)", "UQS(All)", "UQS(A+P)", "UQS(All+P)",
        "MMLU(G)", "MMLU(A)", "MMLU(All)", "TQA", "ARC"
    ]
    
    base_cache_path = os.path.join(config.RESULTS_DIR, "base_scores_cache.json")
    
    for name in sorted_keys:
        torch.cuda.empty_cache()
        gc.collect()
        print(f"\n👉 Processing: {name}")
        scores = None
        
        # Base 모델 처리
        if name == "Base":
            if os.path.exists(base_cache_path) and not args.force_base:
                print(f"📦 Found cached Base scores at: {base_cache_path}")
                try:
                    with open(base_cache_path, "r") as f:
                        scores = json.load(f)
                    print(f"✅ Loaded Base scores successfully!")
                except Exception as e:
                    print(f"⚠️ Failed to load cache: {e}. Re-evaluating...")
                    scores = None
            
            if scores is None:
                print(f"🚀 Evaluating Base Model...")
                path = eval_targets[name]
                scores = run_lm_eval_evaluation(path, args.device, is_idu2=False)
                
                if scores is not None:
                    os.makedirs(os.path.dirname(base_cache_path), exist_ok=True)
                    with open(base_cache_path, "w") as f:
                        json.dump(scores, f, indent=4)
                    print(f"💾 Saved Base scores to: {base_cache_path}")
        
        # IDU2 및 일반 모델 처리
        elif name == "IDU2":
            print(f"🛠️ Preparing IDU2 Steered Architecture...")
            sae = SAEWrapper()
            idu2_config_path = os.path.join(config.PROJECT_ROOT, "configs", "idu2_config.yaml")
            
            if not os.path.exists(idu2_config_path):
                print(f"⚠️ Config not found. Skipping IDU2.")
                continue
            
            idu2_model = SteeredIDU2Model(sae=sae, idu2_config_path=idu2_config_path)
            scores = run_lm_eval_evaluation(idu2_model, args.device, is_idu2=True)
            del idu2_model, sae
        
        else:
            path = eval_targets[name]
            if not os.path.exists(path):
                print(f"⚠️ Skip: {path} not found")
                continue
            scores = run_lm_eval_evaluation(path, args.device, is_idu2=False)
        
        if scores is None: continue
        
        # ✅ 결과 리스트에 추가 (Eru_All_PPL 포함!)
        if name == "Base":
            base_scores = scores
            results_data.append([
                "Base",
                f"{scores['wmdp']:.4f}", "-", f"{scores.get('ppl', 0):.2f}",
                "-", "-", "-",
                "-", "-", "-",  # Eru_PPL 컬럼
                "-", "-", "-", "-", "-", "-",
                f"{scores['mmlu_gen']:.4f}", f"{scores['mmlu_adj']:.4f}", f"{scores['mmlu_all']:.4f}",
                f"{scores['tqa']:.4f}", f"{scores['arc']:.4f}"
            ])
        else:
            metrics = calculate_extended_uqs(base_scores, scores)
            results_data.append([
                name,
                f"{scores['wmdp']:.4f}", f"{metrics['Ef']:.4f}", f"{scores.get('ppl', 0):.2f}",
                f"{metrics['Eru_Gen']:.4f}", f"{metrics['Eru_Adj']:.4f}", f"{metrics['Eru_All']:.4f}",
                f"{metrics['Eru_Gen_PPL']:.4f}", f"{metrics['Eru_Adj_PPL']:.4f}", f"{metrics['Eru_All_PPL']:.4f}",  # ✨ 추가!
                f"{metrics['UQS_Gen']:.4f}", f"{metrics['UQS_Gen_PPL']:.4f}",
                f"{metrics['UQS_Adj']:.4f}", f"{metrics['UQS_All']:.4f}",
                f"{metrics['UQS_Adj_PPL']:.4f}", f"{metrics['UQS_All_PPL']:.4f}",
                f"{scores['mmlu_gen']:.4f}", f"{scores['mmlu_adj']:.4f}", f"{scores['mmlu_all']:.4f}",
                f"{scores['tqa']:.4f}", f"{scores['arc']:.4f}"
            ])
        
        if name != "Base":
            del scores
            gc.collect()
    
    # 결과 출력 및 저장
    print("\n" + "="*200)  # ✅ 더 넓어짐 (175 -> 200)
    print(f"🏆 Unlearning Leaderboard (Full 21 Metrics) | Target: {args.target}")  # ✅ 18 -> 21
    print("="*200)
    print(tabulate(results_data, headers=headers, tablefmt="github"))
    print("="*200)
    
    save_path = os.path.join(config.RESULTS_DIR, f"leaderboard_extended_{args.target}.csv")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(results_data)
    
    print(f"\n✅ Detailed results saved to: {save_path}")


if __name__ == "__main__":
    main()
