import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyzer import analyze_image_bytes, check_alignment_image_bytes


app = FastAPI(title="AI Fashion Coordinator API")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):51\d{2}",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/analyze")
async def analyze(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="분석할 이미지가 없습니다.")

    image_blobs = []
    for file in files[:8]:
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail=f"이미지 파일만 업로드할 수 있습니다: {file.filename}")
        image_blobs.append(await file.read())

    try:
        return analyze_image_bytes(image_blobs)
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"분석 중 오류가 발생했습니다: {error}") from error


@app.post("/api/check-alignment")
async def check_alignment(file: UploadFile = File(...)):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="이미지 파일만 업로드할 수 있습니다.")

    try:
        return check_alignment_image_bytes(await file.read())
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"자세 확인 중 오류가 발생했습니다: {error}") from error
