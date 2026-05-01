from ultralytics import YOLO

def main():
    # 1. 모델 선택 (4080 SUPER의 성능을 살리기 위해 기본 모델보다 큰 'm' 버전을 사용합니다)
    model = YOLO("yolov8m.pt") 

    print("🚀 RTX 4080 SUPER 엔진 가동! 패션 AI 학습을 시작합니다...")

    # 2. 학습 실행
    model.train(
        data="C:/aipj/desktop/data.yaml", # 데이터셋 설정 파일 경로
        epochs=50,             # 전체 데이터를 반복해서 볼 횟수
        imgsz=640,             # 이미지 크기 규격화
        batch=16,              # GPU가 한 번에 처리할 이미지 수 (16GB VRAM에 최적)
        device=0,              # 0번 GPU (4080 SUPER) 사용 지시
        project="C:/aipj/desktop/runs", # 결과물이 저장될 최상위 폴더
        name="fashion_yolo",   # 이번 학습의 프로젝트 이름
        exist_ok=True,         # 폴더가 이미 있으면 덮어쓰기
        workers=8              # 데이터를 메모리로 퍼나르는 속도 향상
    )

if __name__ == "__main__":
    main()