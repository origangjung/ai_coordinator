import { Camera, RotateCcw } from 'lucide-react';
import { useEffect, useState } from 'react';
import { CameraCapture } from './components/CameraCapture.jsx';
import { ResultPanel } from './components/ResultPanel.jsx';
import { analyzeOutfit } from './services/api.js';

export default function App() {
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState('idle');
  const [error, setError] = useState('');
  const [snapshotUrl, setSnapshotUrl] = useState('');
  const [screen, setScreen] = useState('start');

  useEffect(() => {
    return () => {
      if (snapshotUrl) {
        URL.revokeObjectURL(snapshotUrl);
      }
    };
  }, [snapshotUrl]);

  async function handleFramesReady(frames) {
    setStatus('analyzing');
    setScreen('analyzing');
    setError('');
    setSnapshotUrl((currentUrl) => {
      if (currentUrl) {
        URL.revokeObjectURL(currentUrl);
      }

      const lastFrame = frames.at(-1);
      return lastFrame ? URL.createObjectURL(lastFrame) : '';
    });

    try {
      const analysis = await analyzeOutfit(frames);
      setResult(analysis);
      setStatus('done');
      setScreen('result');
    } catch (err) {
      setError(err.message || '분석에 실패했습니다.');
      setStatus('error');
      setScreen('result');
    }
  }

  function clearResult() {
    setResult(null);
    setError('');
    setSnapshotUrl((currentUrl) => {
      if (currentUrl) {
        URL.revokeObjectURL(currentUrl);
      }
      return '';
    });
    setStatus('idle');
  }

  function handleReset() {
    clearResult();
    setScreen('camera');
  }

  function handleCaptureError(err) {
    setResult(null);
    setError(err.message || '카메라를 시작할 수 없습니다.');
    setStatus('error');
    setScreen('result');
  }

  function handleStart() {
    clearResult();
    setScreen('camera');
  }

  function handleGoStart() {
    clearResult();
    setScreen('start');
  }

  return (
    <main className="app-shell">
      {screen === 'start' && (
        <section className="start-screen" aria-label="시작 화면">
          <div className="start-copy">
            <p className="eyebrow">AI Fashion Coordinator</p>
            <h1>오늘의 코디 분석</h1>
            <p>카메라로 착장을 촬영하고 색상, 의류 종류, 전체 조합을 분석합니다.</p>
          </div>
          <button className="start-button" onClick={handleStart}>
            <Camera size={22} />
            시작
          </button>
        </section>
      )}

      {screen === 'camera' && (
        <section className="workspace camera-workspace">
          <CameraCapture
            status={status}
            onFramesReady={handleFramesReady}
            onCaptureError={handleCaptureError}
            onReset={handleReset}
          />
        </section>
      )}

      {screen === 'analyzing' && (
        <section className="analysis-screen" aria-live="polite">
          <div className="buffering-circle" aria-hidden="true" />
          <h1>분석중입니다</h1>
          <p>촬영한 이미지를 기반으로 코디 결과를 정리하고 있어요.</p>
        </section>
      )}

      {screen === 'result' && (
        <section className="result-screen">
          <div className="result-capture-panel">
            <div className="result-screen-header">
              <div>
                <p className="eyebrow">Captured Outfit</p>
                <h1>캡쳐 화면</h1>
              </div>
              <button className="icon-button" onClick={handleGoStart} aria-label="처음으로 돌아가기">
                <RotateCcw size={20} />
              </button>
            </div>
            {snapshotUrl ? (
              <figure className="snapshot-preview result-snapshot">
                <img src={snapshotUrl} alt="촬영된 코디 캡쳐" />
                <figcaption>마지막 캡쳐</figcaption>
              </figure>
            ) : (
              <div className="snapshot-placeholder">캡쳐 이미지가 없습니다.</div>
            )}
          </div>
          <ResultPanel result={result} status={status} error={error} />
        </section>
      )}
    </main>
  );
}
