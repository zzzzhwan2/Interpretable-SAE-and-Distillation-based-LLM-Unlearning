# scripts/00_setup_paths.py

import sys
import os

# 프로젝트 루트 경로를 sys.path에 추가하여 src 모듈을 불러올 수 있게 함
# 현재 파일 위치: IDU-Project/scripts/00_setup_paths.py
# 상위의 상위 폴더(IDU-Project)를 경로에 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.config as config

def main():
    print("="*60)
    print("🛠️  IDU Project Setup: Verifying Paths & Environments")
    print("="*60)
    
    # 1. 디렉토리 생성 (src/config.py에 정의된 함수 사용)
    try:
        config.create_directories()
        print("✅ All directories are ready.")
    except Exception as e:
        print(f"❌ Failed to create directories: {e}")
        sys.exit(1)

    # 2. 설정 정보 출력
    print("\n[Configuration Summary]")
    config.print_config()
    
    # 3. scratch2 경로 확인 (중요)
    if not os.path.exists(config.STORAGE_BASE_DIR):
        print(f"\n⚠️  WARNING: Storage directory '{config.STORAGE_BASE_DIR}' does not exist!")
        print("   Please check if the path is correct or if you have write permissions.")
    else:
        print(f"\n✅ Storage check passed: {config.STORAGE_BASE_DIR}")

    print("\n🎉 Setup complete! You can now run '01_extract_forget_retain_features.py'.")

if __name__ == "__main__":
    main()