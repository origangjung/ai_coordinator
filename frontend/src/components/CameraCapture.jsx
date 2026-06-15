import { Camera, RefreshCcw, ScanLine, Square } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { checkAlignment } from '../services/api.js';

const CAPTURE_SECONDS = 5;
const CAPTURE_INTERVAL_MS = 750;
const ALIGN_CHECK_INTERVAL_MS = 1200;

export function CameraCapture({ status, onFramesReady, onCaptureError, onReset }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const captureTimerRef = useRef(null);
  const countdownTimerRef = useRef(null);
  const finishTimerRef = useRef(null);
  const alignTimerRef = useRef(null);
  const alignmentCheckingRef = useRef(false);
  const cameraStateRef = useRef('idle');
  const framesRef = useRef([]);
  const [countdown, setCountdown] = useState(CAPTURE_SECONDS);
  const [alignment, setAlignment] = useState({ top: false, bottom: false, ready: false });
  const [cameraState, setCameraState] = useState('idle');

  useEffect(() => {
    return () => {
      stopTimers();
      stopCamera();
    };
  }, []);

  function updateCameraState(nextState) {
    cameraStateRef.current = nextState;
    setCameraState(nextState);
  }

  async function startCamera() {
    resetLocalState();
    onReset();
    updateCameraState('starting');

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });

      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      updateCameraState('positioning');
      beginAlignmentChecks();
    } catch (error) {
      updateCameraState('idle');
      onCaptureError(error);
    }
  }

  function beginAlignmentChecks() {
    setAlignment({ top: false, bottom: false, ready: false });
    runAlignmentCheck();
    alignTimerRef.current = window.setInterval(runAlignmentCheck, ALIGN_CHECK_INTERVAL_MS);
  }

  async function runAlignmentCheck() {
    if (alignmentCheckingRef.current || cameraStateRef.current === 'capturing') {
      return;
    }

    alignmentCheckingRef.current = true;
    try {
      const frame = await captureBlob(0.74);
      if (!frame) {
        return;
      }

      const nextAlignment = await checkAlignment(frame);
      setAlignment(nextAlignment);
      if (nextAlignment.ready && cameraStateRef.current !== 'capturing') {
        stopAlignmentChecks();
        window.setTimeout(startCapture, 450);
      }
    } catch (error) {
      setAlignment({ top: false, bottom: false, ready: false });
    } finally {
      alignmentCheckingRef.current = false;
    }
  }

  function startCapture() {
    framesRef.current = [];
    setCountdown(CAPTURE_SECONDS);
    updateCameraState('capturing');
    beginCaptureTimers();
  }

  function beginCaptureTimers() {
    captureFrame();
    captureTimerRef.current = window.setInterval(captureFrame, CAPTURE_INTERVAL_MS);
    countdownTimerRef.current = window.setInterval(() => {
      setCountdown((value) => Math.max(value - 1, 0));
    }, 1000);
    finishTimerRef.current = window.setTimeout(finishCapture, CAPTURE_SECONDS * 1000);
  }

  function captureFrame() {
    captureBlob(0.88).then((blob) => {
      if (blob) {
        framesRef.current.push(blob);
      }
    });
  }

  function captureBlob(quality) {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.videoWidth === 0) {
      return Promise.resolve(null);
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext('2d');
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve) => {
      canvas.toBlob(resolve, 'image/jpeg', quality);
    });
  }

  async function finishCapture() {
    const finalFrame = await captureBlob(0.88);
    if (finalFrame) {
      framesRef.current.push(finalFrame);
    }
    stopTimers();
    stopCamera();
    updateCameraState('finished');
    onFramesReady(framesRef.current.slice(-8));
  }

  function resetLocalState() {
    stopTimers();
    framesRef.current = [];
    setCountdown(CAPTURE_SECONDS);
    setAlignment({ top: false, bottom: false, ready: false });
  }

  function resetCapture() {
    resetLocalState();
    stopCamera();
    updateCameraState('idle');
    onReset();
  }

  function stopTimers() {
    if (captureTimerRef.current) {
      window.clearInterval(captureTimerRef.current);
      captureTimerRef.current = null;
    }
    if (countdownTimerRef.current) {
      window.clearInterval(countdownTimerRef.current);
      countdownTimerRef.current = null;
    }
    if (finishTimerRef.current) {
      window.clearTimeout(finishTimerRef.current);
      finishTimerRef.current = null;
    }
    if (alignTimerRef.current) {
      window.clearInterval(alignTimerRef.current);
      alignTimerRef.current = null;
    }
  }

  function stopAlignmentChecks() {
    if (alignTimerRef.current) {
      window.clearInterval(alignTimerRef.current);
      alignTimerRef.current = null;
    }
  }

  function stopCamera() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }

  const isStarting = cameraState === 'starting';
  const isPositioning = cameraState === 'positioning';
  const isCapturing = cameraState === 'capturing';
  const isBusy = isStarting || isPositioning || isCapturing || status === 'analyzing';
  const guideTitle = isPositioning ? '자세를 맞춰 주세요' : isCapturing ? '5초 촬영 중' : '분석 준비';
  const guideText = isPositioning
    ? '상의와 하의가 모두 인식되면 자동으로 5초 촬영을 시작합니다.'
    : isCapturing
      ? '움직이지 말고 정면을 바라봐 주세요. 마지막 장면이 결과 화면의 캡쳐로 표시됩니다.'
      : '분석 시작을 누르면 카메라 가이드가 표시됩니다.';

  return (
    <section className="camera-panel">
      <div className="camera-header">
        <div>
          <p className="eyebrow">AI Fashion Coordinator</p>
          <h1>오늘의 코디 분석</h1>
        </div>
        <div className="timer" aria-live="polite">
          {isCapturing ? `${countdown}s` : isPositioning ? 'SCAN' : 'READY'}
        </div>
      </div>

      <div className={`viewfinder ${isCapturing ? 'is-live' : ''} ${isPositioning ? 'is-positioning' : ''}`}>
        <video ref={videoRef} playsInline muted />
        <canvas ref={canvasRef} aria-hidden="true" />
        <div className="human-guide" aria-hidden="true">
          <span className="guide-head" />
          <span className="guide-body" />
          <span className="guide-leg left" />
          <span className="guide-leg right" />
        </div>
        <div className="scan-frame">{isCapturing ? <ScanLine size={42} /> : <Camera size={48} />}</div>
        <div className="pose-guide" aria-live="polite">
          <strong>{guideTitle}</strong>
          <span>{guideText}</span>
          {isPositioning && (
            <ul>
              <li>머리부터 발끝까지 프레임 안에 들어오게 맞추기</li>
              <li>상의와 하의가 몸통 중앙에 잘 보이게 서기</li>
              <li>밝은 곳에서 정면을 보고 잠시 멈추기</li>
            </ul>
          )}
          {isPositioning && (
            <div className="alignment-status">
              <span className={alignment.top ? 'ok' : ''}>상의</span>
              <span className={alignment.bottom ? 'ok' : ''}>하의</span>
            </div>
          )}
        </div>
      </div>

      <div className="camera-actions">
        <button className="primary-button" onClick={startCamera} disabled={isBusy}>
          <Camera size={20} />
          분석 시작
        </button>
        <button className="ghost-button" onClick={resetCapture} disabled={isCapturing}>
          {status === 'done' || status === 'error' ? <RefreshCcw size={19} /> : <Square size={18} />}
          초기화
        </button>
      </div>
    </section>
  );
}
