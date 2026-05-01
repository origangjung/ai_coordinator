import os
import shutil
import yaml

def convert_dataset():
    # 1. 경로 설정 (로그에 나타난 실제 다운로드 폴더 반영)
    raw_root = r"C:\aipj\raw_datasets\clothing-detection\Clothing-Detection-1"
    out_root = r"C:\aipj\desktop\dataset"
    
    # 2. 클래스 통합 규칙 (상의: 0, 하의: 1)
    # 원본 데이터셋에 있을 법한 영문 클래스명들을 모두 포함했습니다.
    top_names = ['jacket', 'shirt', 'top', 't-shirt', 'hoodie', 'sweater', 'coat']
    bottom_names = ['pants', 'shorts', 'skirt', 'jeans', 'trousers']
    
    yaml_path = os.path.join(raw_root, "data.yaml")
    if not os.path.exists(yaml_path):
        print("에러: 원본 data.yaml을 찾을 수 없습니다. 경로를 확인해주세요.")
        return

    # 원본 클래스 이름 읽어오기
    with open(yaml_path, 'r', encoding='utf-8') as f:
        raw_yaml = yaml.safe_load(f)
    raw_names = raw_yaml['names'] 
    
    subsets = {'train': 'train', 'valid': 'val'}
    
    for raw_sub, out_sub in subsets.items():
        img_out = os.path.join(out_root, "images", out_sub)
        lbl_out = os.path.join(out_root, "labels", out_sub)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        img_src = os.path.join(raw_root, raw_sub, "images")
        lbl_src = os.path.join(raw_root, raw_sub, "labels")
        
        print(f"\n[{raw_sub}] 데이터 변환 및 복사를 시작합니다...")
        count = 0
        
        for label_file in os.listdir(lbl_src):
            if not label_file.endswith(".txt"): continue
            
            new_labels = []
            with open(os.path.join(lbl_src, label_file), 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.split()
                    if not parts: continue
                    class_id = int(parts[0])
                    class_name = raw_names[class_id].lower()
                    
                    # 상의/하의 판단 후 번호 변경
                    new_id = -1
                    if any(name in class_name for name in top_names):
                        new_id = 0 # top
                    elif any(name in class_name for name in bottom_names):
                        new_id = 1 # bottom
                    
                    if new_id != -1:
                        parts[0] = str(new_id)
                        new_labels.append(" ".join(parts))
            
            # 유효한(상의 또는 하의) 데이터가 있는 경우에만 새로운 폴더로 저장
            if new_labels:
                with open(os.path.join(lbl_out, label_file), 'w', encoding='utf-8') as f:
                    f.write("\n".join(new_labels))
                
                base_name = os.path.splitext(label_file)[0]
                # 이미지 확장자가 jpg, jpeg, png일 경우를 모두 대비
                for ext in ['.jpg', '.jpeg', '.png']:
                    img_file = base_name + ext
                    if os.path.exists(os.path.join(img_src, img_file)):
                        shutil.copy(os.path.join(img_src, img_file), os.path.join(img_out, img_file))
                        break
                count += 1
        
        print(f"완료: {out_sub} 폴더에 {count}개의 이미지가 준비되었습니다.")

if __name__ == "__main__":
    convert_dataset()