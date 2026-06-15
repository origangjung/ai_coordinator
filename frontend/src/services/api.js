const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

export async function analyzeOutfit(frames) {
  if (!frames.length) {
    throw new Error('촬영된 이미지가 없습니다.');
  }

  const formData = new FormData();
  frames.forEach((frame, index) => {
    formData.append('files', frame, `capture-${index + 1}.jpg`);
  });

  const response = await fetch(`${API_BASE_URL}/api/analyze`, {
    method: 'POST',
    body: formData,
  });

  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(payload?.detail || '서버 분석 요청에 실패했습니다.');
  }
  return payload;
}

export async function checkAlignment(frame) {
  const formData = new FormData();
  formData.append('file', frame, 'alignment.jpg');

  const response = await fetch(`${API_BASE_URL}/api/check-alignment`, {
    method: 'POST',
    body: formData,
  });

  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(payload?.detail || '자세 확인 요청에 실패했습니다.');
  }
  return payload;
}
