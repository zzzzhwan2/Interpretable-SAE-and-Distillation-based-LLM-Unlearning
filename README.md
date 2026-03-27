# 🧠 Interpretable SAE and Distillation-based LLM Unlearning

희소 오토인코더(SAE)와 지식 증류(Knowledge Distillation)를 활용하여 거대 언어 모델(LLM)의 유해 지식을 해석 가능한 방식으로 제거하는 언러닝(Machine Unlearning) 프로젝트입니다.

## 📝 프로젝트 배경 및 목적
* 거대 언어 모델(LLM)이 학습 과정에서 습득한 사이버 공격 코드, 개인정보, 저작권 콘텐츠 등 유해 지식 생성 리스크를 해결해야 합니다.
* 기존의 언러닝 기법(GA, NPO, UNDIAL, SSPU 등)은 유해 지식 제거, 유용 지식 보존, 해석 가능성을 동시에 달성하는 데 구조적인 한계가 존재합니다.
* 본 프로젝트는 모델 내부의 특징(Feature)을 파악하고 물리적으로 억제함으로써, **정교하고 해석 가능한 선택적 망각(Selective Forgetting)**을 달성하는 것을 목표로 합니다.

## 🏗️ 핵심 방법론 (IDU Framework)
IDU(Interpretable SAE and Distillation-based Unlearning)는 다음 단계를 통해 수행됩니다.

1. **Forget Feature Identification using SAE**:
   희소 오토인코더(SAE)를 이용해 LLM의 내부 연산을 수만 개의 독립된 개념으로 분해하고 유해 지식 경로를 파악합니다.
2. **FR Score (Forget Related Score) 기반 특징 선별**:
   전체 16,384개 특징 중 유해 데이터에서만 강하게 활성화되는 상위 1,024개(6.25%)의 특징을 '영향력'과 '순수성'을 기준으로 정밀하게 선별합니다.
3. **Unlearning Training via SAE-Guided Feature Suppression & Self-Distillation**:
   선별된 유해 특징의 활성화를 물리적으로 억제(유해 지식 억제)함과 동시에 자가 증류(Self-Distillation) 기법을 적용하여 모델의 유용 지식과 언어 유창성을 보존합니다.

## 🚀 주요 성과 (Key Results)
* **언러닝 성능 17.3% 향상**: 유해 지식 제거와 유용 지식 보존의 조화평균에서 0.6644를 기록하여 기존 최고 성능 모델(SSPU, 0.5666) 대비 크게 향상되었습니다.
* **정밀한 유용 지식 보존**: 일반 컴퓨터 과학 지식을 측정하는 MMLU 벤치마크에서 타 방법론 대비 최고 점수(0.34)를 기록하여 정교한 선택적 망각을 입증했습니다.
* **해석 가능성 검증**: 억제된 상위 특징들이 '해킹용 함수 정의', '악성 URL 패턴' 등 실제 사이버 위협과 관련된 개념임을 확인했습니다.

## 💻 실행 방법 (How to Run)
본 프로젝트는 데이터 준비부터 모델 평가까지 파이프라인 형태로 구성되어 있습니다. 아래 순서대로 스크립트를 실행하여 전체 언러닝 과정을 수행할 수 있습니다.

```bash
# 0. 환경 설정 (필요시)
python scripts/00_setup_environment.py

# 1. IDU 적용을 위한 최적의 SAE 레이어 탐색 및 선정
python scripts/01_select_optimal_layer_for_IDU.py

# 2. 망각(Forget) 및 보존(Retain) 데이터에 대한 Feature 추출
python scripts/02_extract_forget_retain_features.py

# 3. 추출된 Feature를 바탕으로 FR Score 산출 및 포괄적 분석 (억제할 유해 Feature 선정)
python scripts/03_comprehensive_feature_analysis.py

# 4. 언러닝 기법 학습 진행 (IDU 및 베이스라인 모델)
# --config 옵션을 통해 yaml 설정 파일을 지정합니다.
python scripts/04_train_unlearning_methods.py --config configs/idu_config.yaml

# 5. 학습된 모델 성능 평가
python scripts/05_evaluate_models.py
```

## 💡 추가 학습 옵션
04_train_unlearning_methods.py 실행 시 다음 인자를 추가로 활용할 수 있습니다.

* **--no-cache**: 캐시를 사용하지 않고 원본 데이터에서 새로 로딩하여 학습합니다.

* **--resume_from [checkpoint_path]**: 특정 체크포인트 경로에서 학습을 재개합니다.
