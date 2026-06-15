# 파일 위치: ai_pj/test/test_yolo.py
import cv2
from ultralytics import YOLO

def main():
    # 1. 노트북으로 가져온 나의 모델(뇌) 불러오기
    model = YOLO("laptop/models/best.pt")

    # 2. 노트북 기본 웹캠 켜기 (0번은 내장 카메라를 의미합니다)
    cap = cv2.VideoCapture(0)
    
    print("🚀 웹캠 창이 열리면 옷을 비춰보세요! (종료하려면 영어 'q'를 누르세요)")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("웹캠을 읽을 수 없습니다.")
            break

        # 3. 실시간 화면(frame)을 모델에 넣어서 상/하의 찾기
        results = model(frame)

        # 4. 찾은 결과를 원래 화면 위에 네모 박스로 그리기
        annotated_frame = results[0].plot()

        # 5. 박스가 그려진 화면을 팝업창으로 띄워주기
        cv2.imshow("Fashion AI - Top/Bottom Detection", annotated_frame)

        # 'q' 키를 누르면 종료
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # 창 닫고 카메라 연결 해제
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()