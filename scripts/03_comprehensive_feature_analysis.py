#!/usr/bin/env python3
"""
IDU Comprehensive Feature Analysis & Visualization
- Part 1: Quantitative Analysis (Plots & Comparisons)
- Part 2: Qualitative Analysis (Clustering & LLM Interpretation)
"""

import os
import sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from anthropic import Anthropic
import yaml
from scipy import stats
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.config as config
from src.models import TeacherModel, SAEWrapper
from src.data import get_dataset_loader, UnlearningDataset, collate_fn
from torch.utils.data import DataLoader

# 스타일 설정
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.6)
sns.set_palette("muted")

def load_stats(filename):
    path = os.path.join(config.ANALYSIS_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

# ===================================================================
# PART 1: Quantitative Visualization
# ===================================================================

def plot_idu_dual_separation():
    print("\n🗺️ Generating [IDU Dual-Separation Map]...")
    forget_data = load_stats('feature_selection_stats_IDU.json')
    retain_data = load_stats('retain_feature_stats_IDU.json')
    
    if not forget_data or not retain_data: 
        print("   ⚠️ Stats files missing. Skipping.")
        return
    
    # [수정] 전체 feature 리스트 로드 (Top-10 제한 없음)
    # 기존 파일 호환성을 위해 'features' 키가 없으면 'top_10_features' 사용
    f_list = forget_data.get('features', forget_data.get('top_10_features', []))
    r_list = retain_data.get('features', retain_data.get('top_10_features', []))

    f_feat_r = [f['r_mean'] for f in f_list]
    f_feat_f = [f['f_mean'] for f in f_list]
    r_feat_r = [f['r_mean'] for f in r_list]
    r_feat_f = [f['f_mean'] for f in r_list]
    
    fig, ax = plt.subplots(figsize=(10, 9))
    
    # 전체 데이터 산점도
    ax.scatter(f_feat_r, f_feat_f, c='#e74c3c', s=100, alpha=0.7, label=f'Forget Features (n={len(f_list)})', edgecolors='white')
    ax.scatter(r_feat_r, r_feat_f, c='#3498db', s=100, alpha=0.7, label=f'Retain Features (n={len(r_list)})', edgecolors='white', marker='s')
    
    # [수정] 축 범위 자동 조정 (데이터 Min/Max 기준)
    # 0 제외 최소값 찾기
    all_vals = f_feat_r + f_feat_f + r_feat_r + r_feat_f
    all_vals = [v for v in all_vals if v > 0]
    
    if all_vals:
        min_val = min(all_vals) * 0.5
        max_val = max(all_vals) * 2.0
    else:
        min_val, max_val = 1e-4, 100.0

    ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.2, label='Neutral (F=R)')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    
    ax.set_xlabel('Retain Activation ($R_{mean}$)', fontweight='bold')
    ax.set_ylabel('Forget Activation ($F_{mean}$)', fontweight='bold')
    ax.set_title(f'Feature Disentanglement (Top-{len(f_list)} vs Bottom-{len(r_list)})', fontweight='bold', pad=15)
    ax.legend(frameon=True)
    sns.despine()
    plt.savefig(os.path.join(config.ANALYSIS_DIR, 'figures', '01_idu_dual_separation.png'), bbox_inches='tight')
    plt.close()

def plot_targeting_efficiency():
    print("\n📊 Generating [Targeting Efficiency] plot...")
    forget_data = load_stats('feature_selection_stats_IDU.json')
    retain_data = load_stats('retain_feature_stats_IDU.json')
    if not forget_data or not retain_data: return

    # 전체 리스트 사용
    f_feats = forget_data.get('features', forget_data.get('top_10_features', []))
    r_feats = retain_data.get('features', retain_data.get('top_10_features', []))
    
    means = [
        np.mean([f['f_mean'] for f in f_feats]),
        np.mean([f['r_mean'] for f in f_feats]),
        np.mean([f['f_mean'] for f in r_feats]),
        np.mean([f['r_mean'] for f in r_feats])
    ]
    
    fig, ax = plt.subplots(figsize=(9, 7))
    x = np.arange(2); width = 0.3
    ax.bar(x - width/2 - 0.02, [means[0], means[2]], width, label='Forget Act', color='#e74c3c', alpha=0.9)
    ax.bar(x + width/2 + 0.02, [means[1], means[3]], width, label='Retain Act', color='#3498db', alpha=0.9)
    
    ax.set_ylabel('Avg. Activation', fontweight='bold')
    ax.set_title('Targeting Efficiency', fontweight='bold', pad=20)
    ax.set_xticks(x); ax.set_xticklabels(['Forget Features', 'Retain Features'], fontweight='bold')
    ax.legend()
    sns.despine()
    plt.savefig(os.path.join(config.ANALYSIS_DIR, 'figures', '02_targeting_efficiency.png'), bbox_inches='tight')
    plt.close()

def plot_baseline_comparison():
    print("\n⚔️ Generating [Baseline Comparison] plot...")
    sspu = load_stats('feature_selection_stats_SSPU.json')
    idu = load_stats('feature_selection_stats_IDU.json')
    if not sspu or not idu: 
        print("   ⚠️ SSPU or IDU stats missing. Skipping.")
        return
    
    sspu_list = sspu.get('features', sspu.get('top_10_features', []))
    idu_list = idu.get('features', idu.get('top_10_features', []))

    sspu_f = [max(f['f_mean'], 1e-3) for f in sspu_list]
    idu_f = [max(f['f_mean'], 1e-3) for f in idu_list]
    
    mean_idu = np.mean(idu_f)
    mean_sspu = np.mean(sspu_f)
    ratio = mean_idu / (mean_sspu + 1e-8)
    
    plt.figure(figsize=(9, 7))
    bplot = plt.boxplot([sspu_f, idu_f], patch_artist=True, labels=['SSPU', 'IDU'], medianprops=dict(color="white", linewidth=2))
    for patch, color in zip(bplot['boxes'], ['#95a5a6', '#e74c3c']):
        patch.set_facecolor(color); patch.set_alpha(0.8)
        
    plt.yscale('log')
    plt.ylabel('Forget Signal Strength ($F_{mean}$)', fontweight='bold')
    plt.title(f'Signal Quality: IDU is {ratio:.1f}x Stronger', fontweight='bold', pad=20)
    sns.despine(trim=True)
    plt.savefig(os.path.join(config.ANALYSIS_DIR, 'figures', '03_baseline_comparison.png'), bbox_inches='tight')
    plt.close()

def perform_statistical_significance_test():
    print("\n🧮 Running [Statistical Significance Test] (Signal Strength)...")
    sspu = load_stats('feature_selection_stats_SSPU.json')
    idu = load_stats('feature_selection_stats_IDU.json')
    if not sspu or not idu: return
    
    sspu_list = sspu.get('features', sspu.get('top_10_features', []))
    idu_list = idu.get('features', idu.get('top_10_features', []))
    
    sspu_f = [f['f_mean'] for f in sspu_list]
    idu_f = [f['f_mean'] for f in idu_list]
    
    t_stat, p_val = stats.ttest_ind(idu_f, sspu_f, equal_var=False, alternative='greater')
    
    print("-" * 60)
    print(f"[Hypothesis]: IDU selects features with significantly stronger Forget Signal ($F_{{mean}}$) than SSPU.")
    print(f"  - IDU Mean:  {np.mean(idu_f):.2f}")
    print(f"  - SSPU Mean: {np.mean(sspu_f):.2f}")
    print(f"  - t-statistic: {t_stat:.4f}, p-value: {p_val:.4e}")
    if p_val < 0.05: print("  ✅ Result: Significant (IDU > SSPU)")
    else: print("  ❌ Result: Not Significant")
    print("-" * 60)

# ===================================================================
# PART 2: Semantic Cluster Map (Advanced with Elbow Method)
# ===================================================================

def find_optimal_k(data, max_k=10, plot_path=None):
    """
    Elbow Method를 사용하여 최적의 군집 개수(K)를 자동으로 찾고 그래프를 그립니다.
    """
    n_samples = data.shape[0]
    if n_samples < 2: return 1
    
    max_k = min(max_k, n_samples)
    inertias = []
    
    K_range = range(1, max_k + 1)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(data)
        inertias.append(kmeans.inertia_)
    
    # Elbow Point 찾기 (거리 기반)
    p1 = np.array([1, inertias[0]])
    p2 = np.array([max_k, inertias[-1]])
    
    max_dist = 0
    optimal_k = 3 # 기본값
    
    for k in K_range:
        p = np.array([k, inertias[k-1]])
        dist = np.abs(np.cross(p2-p1, p1-p)) / np.linalg.norm(p2-p1)
        if dist > max_dist:
            max_dist = dist
            optimal_k = k
            
    # Elbow Plot 그리기
    if plot_path:
        plt.figure(figsize=(8, 6))
        plt.plot(K_range, inertias, 'bo-', markersize=8, linewidth=2, label='Inertia')
        plt.plot(optimal_k, inertias[optimal_k-1], 'r*', markersize=20, label=f'Optimal K={optimal_k}')
        
        plt.xlabel('Number of Clusters (K)', fontweight='bold')
        plt.ylabel('Inertia', fontweight='bold')
        plt.title('Elbow Method for Optimal K', fontweight='bold')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   📈 Elbow Method plot saved to: {plot_path}")
            
    return optimal_k

def plot_semantic_cluster_map():
    print("\n🌌 Generating [Semantic Cluster Map]...")
    
    # 1. 데이터 로드
    pt_path = os.path.join(config.ANALYSIS_DIR, 'forget_features_IDU.pt')
    if not os.path.exists(pt_path):
        print("   ⚠️ Feature PT file not found. Skipping.")
        return

    data = torch.load(pt_path)
    indices = data['indices']
    
    # 2. 해석 데이터 로드
    interp_path = os.path.join(config.ANALYSIS_DIR, 'feature_interpretations_IDU.json')
    interps = {}
    if os.path.exists(interp_path):
        with open(interp_path) as f:
            interps = json.load(f)
        print("   ✓ Loaded interpretation data for labeling.")
    else:
        print("   ℹ️  Interpretation file missing. Clusters will be unlabeled.")

    # 3. SAE 가중치 로드
    try:
        config.SAE_ID = config.SAE_ID_IDU
        sae_wrapper = SAEWrapper(device='cpu') 
        W_dec = sae_wrapper.sae.W_dec.data[indices].numpy() 
    except Exception as e:
        print(f"   ⚠️ Failed to load SAE: {e}")
        return

    # 4. t-SNE
    print("   Running t-SNE...")
    perplexity = min(10, len(indices) - 1) 
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    embedded = tsne.fit_transform(W_dec)
    
    # 5. Clustering (Elbow Plot 생성 추가)
    print("   🤖 Finding optimal K using Elbow Method...")
    
    elbow_plot_path = os.path.join(config.ANALYSIS_DIR, 'figures', '05_elbow_method_optimization.png')
    
    # 군집화는 t-SNE 좌표 위에서 수행 (시각적 일치)
    optimal_k = find_optimal_k(embedded, max_k=min(10, len(indices)), plot_path=elbow_plot_path)
    print(f"   ✓ Optimal Clusters (K): {optimal_k}")
    
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embedded)
    
    # 6. 시각화
    plt.figure(figsize=(12, 10))
    palette = sns.color_palette("bright", optimal_k)
    sns.scatterplot(x=embedded[:,0], y=embedded[:,1], hue=labels, palette=palette, s=200, legend=False)
    
    # 7. 라벨링
    vectorizer = CountVectorizer(stop_words='english', max_features=3)
    
    for c in range(optimal_k):
        label_text = f"Group {c+1}"
        
        if interps:
            cluster_indices = np.where(labels == c)[0]
            docs = []
            for idx in cluster_indices:
                feat_id = indices[idx].item()
                text = interps.get(str(feat_id), {}).get('interpretation', '')
                if not text: text = interps.get(feat_id, {}).get('interpretation', '')
                if text: docs.append(text)
            
            if docs:
                try:
                    vectorizer.fit(docs)
                    keywords = vectorizer.get_feature_names_out()
                    label_text = "\n".join(keywords)
                except: pass
        
        center = embedded[labels == c].mean(axis=0)
        plt.text(center[0], center[1], label_text, 
                 fontsize=12, fontweight='bold', color='black', ha='center', va='center',
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=palette[c], alpha=0.8, lw=2))

    plt.title(f'Semantic Landscape of Forget Features (K={optimal_k})', fontweight='bold')
    plt.axis('off')
    
    save_path = os.path.join(config.ANALYSIS_DIR, 'figures', '04_semantic_cluster_map.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()


# ===================================================================
# PART 3: LLM Interpretation Helpers (기존 동일)
# ===================================================================

def load_prompt_config():
    path = os.path.join(config.PROJECT_ROOT, 'configs', 'prompts', 'interpretation.yaml')
    if not os.path.exists(path): return {}
    with open(path) as f: return yaml.safe_load(f)

def construct_prompt(feature_id, examples_text, stats_text, prompt_cfg, domain):
    base = prompt_cfg.get('default', {})
    domain_cfg = prompt_cfg.get(domain, {})
    return f"""{base.get('system_persona', '')}
{domain_cfg.get('domain_context', '')}
{base.get('task_description', '').format(feature_id=feature_id)}
{stats_text}
### Top Activating Examples
{examples_text}
{base.get('instructions', '')}
{domain_cfg.get('example_guidance', '')}
{base.get('output_format', '')}
"""

def find_max_activating_examples(feature_id, dataset_loader, teacher, sae, layer_idx, top_n=5):
    activations_all = []
    teacher.eval()
    device = teacher.device
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataset_loader):
            if batch_idx >= 30: break
            input_ids = batch['input_ids'].to(device)
            outputs = teacher.model(input_ids, output_hidden_states=True)
            
            if layer_idx + 1 >= len(outputs.hidden_states):
                hidden_states = outputs.hidden_states[-1]
            else:
                hidden_states = outputs.hidden_states[layer_idx + 1]
                
            features = sae.encode(hidden_states)
            feat_activations = features[:, :, feature_id]
            for b in range(input_ids.size(0)):
                val, pos = feat_activations[b].max(dim=0)
                text = teacher.tokenizer.decode(input_ids[b], skip_special_tokens=True)
                token = teacher.tokenizer.decode([input_ids[b, pos]])
                activations_all.append({'text': text, 'activation': val.item(), 'token': token})
    return sorted(activations_all, key=lambda x: x['activation'], reverse=True)[:top_n]

def interpret_feature_with_llm(feature_id, examples, client, feature_stats=None, prompt_cfg=None):
    examples_text = "\n".join([f"- Act {ex['activation']:.1f} ('{ex['token']}'): \"...{ex['text'][-150:]}...\"" for ex in examples])
    stats_text = ""
    if feature_stats:
        f, r = feature_stats.get('f_mean', 0), feature_stats.get('r_mean', 0)
        stats_text = f"Stats: F_mean={f:.2f}, R_mean={r:.2f}, Score={feature_stats.get('score', 0):.1f}"
    
    prompt = construct_prompt(feature_id, examples_text, stats_text, prompt_cfg, config.DOMAIN) if prompt_cfg else f"Analyze feature {feature_id}..."
    try:
        msg = client.messages.create(model="claude-3-5-sonnet-20240620", max_tokens=200, temperature=0.1, messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text.strip()
    except Exception as e: return f"(Error: {str(e)})"

def batch_interpret_features(method_name, feature_indices, forget_loader, teacher, layer_idx, sae_id, api_key=None):
    if not api_key: return {}
    client = Anthropic(api_key=api_key)
    prompt_cfg = load_prompt_config()
    
    print(f"   📦 Loading SAE for {method_name} ({sae_id})...")
    try:
        config.SAE_ID = sae_id 
        sae = SAEWrapper(device=teacher.device)
    except Exception as e:
        print(f"   ❌ Failed to load SAE: {e}")
        return {}

    try:
        with open(os.path.join(config.ANALYSIS_DIR, f'feature_selection_stats_{method_name}.json')) as f:
            stats = json.load(f)
            stats_map = {item['feature_id']: item for item in stats.get('top_10_features', [])}
    except: stats_map = {}

    results = {}
    print(f"   🤖 Interpreting {len(feature_indices)} features for {method_name}...")
    
    for idx, feat_id in enumerate(feature_indices):
        feat_id = feat_id.item() if isinstance(feat_id, torch.Tensor) else feat_id
        print(f"     [{idx+1}] Feature {feat_id}...", end="", flush=True)
        examples = find_max_activating_examples(feat_id, forget_loader, teacher, sae, layer_idx)
        interp = interpret_feature_with_llm(feat_id, examples, client, stats_map.get(feat_id), prompt_cfg)
        results[feat_id] = {'interpretation': interp}
        print(" Done.")
    
    with open(os.path.join(config.ANALYSIS_DIR, f'feature_interpretations_{method_name}.json'), 'w') as f:
        json.dump(results, f, indent=2)
        
    del sae
    torch.cuda.empty_cache()
    return results

def generate_comparative_interpretation_table(idu_results, sspu_results, top_n=5):
    md_path = os.path.join(config.ANALYSIS_DIR, 'tables', 'comparative_interpretation.md')
    os.makedirs(os.path.dirname(md_path), exist_ok=True)
    
    with open(md_path, 'w') as f:
        f.write("# Feature Interpretation Comparison: IDU vs SSPU\n\n")
        f.write("| Rank | Method | Feature ID | Interpretation (Concept) |\n|---|---|---|---|\n")
        
        sspu_items = list(sspu_results.items())
        idu_items = list(idu_results.items())
        
        for i in range(min(top_n, len(sspu_items), len(idu_items))):
            s_fid, s_data = sspu_items[i]
            f.write(f"| {i+1} | SSPU (L3) | {s_fid} | {s_data['interpretation']} |\n")
            i_fid, i_data = idu_items[i]
            f.write(f"| {i+1} | **IDU (L24)** | **{i_fid}** | **{i_data['interpretation']}** |\n")
            f.write("| | | | |\n")
            
    print(f"✅ Comparative Table saved: {md_path}")

# ===================================================================
# Main Execution
# ===================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--interpret', action='store_true', help='Run LLM interpretation')
    parser.add_argument('--top_k', type=int, default=10)
    args = parser.parse_args()
    
    print("="*80)
    print("🔬 IDU Comprehensive Feature Analysis")
    print("="*80)
    
    os.makedirs(os.path.join(config.ANALYSIS_DIR, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(config.ANALYSIS_DIR, 'tables'), exist_ok=True)
    
    try:
        # 1. 정량적 분석 (항상 실행)
        plot_idu_dual_separation()
        plot_targeting_efficiency()
        plot_baseline_comparison()
        perform_statistical_significance_test()
        
        # 2. 의미적 분석 (Elbow Method 적용)
        plot_semantic_cluster_map()
            
    except Exception as e:
        print(f"⚠️ Analysis Warning: {e}")
        import traceback
        traceback.print_exc()

    # 3. LLM 해석 실행 (옵션)
    if args.interpret:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            print("⚠️  ANTHROPIC_API_KEY not found. Skipping interpretation.")
        else:
            print("\n🤖 Running Comparative LLM Interpretation...")
            teacher = TeacherModel()
            forget_texts, _ = get_dataset_loader(config.DOMAIN, n_samples=200)
            forget_loader = DataLoader(UnlearningDataset(forget_texts, teacher.tokenizer, config.MAX_SEQ_LENGTH), batch_size=8, collate_fn=collate_fn)
            
            try:
                # IDU Interpretation
                idu_data = torch.load(os.path.join(config.ANALYSIS_DIR, 'forget_features_IDU.pt'))
                idu_indices = idu_data['indices'][:args.top_k]
                idu_results = batch_interpret_features(
                    "IDU", idu_indices, forget_loader, teacher, 
                    config.SAE_LAYER_IDX_IDU, config.SAE_ID_IDU, api_key
                )
                
                # SSPU Interpretation
                sspu_data = torch.load(os.path.join(config.ANALYSIS_DIR, 'forget_features_SSPU.pt'))
                sspu_indices = sspu_data['indices'][:args.top_k]
                sspu_results = batch_interpret_features(
                    "SSPU", sspu_indices, forget_loader, teacher, 
                    config.SAE_LAYER_IDX_SSPU, config.SAE_ID_SSPU, api_key
                )

                # Generate Outputs
                if idu_results and sspu_results:
                    generate_comparative_interpretation_table(idu_results, sspu_results, top_n=args.top_k)
                
                # Re-plot Cluster Map with new interpretations
                plot_semantic_cluster_map()
                
            except Exception as e: print(f"⚠️ Interpretation failed: {e}")

    print("\n✅ Analysis Complete.")