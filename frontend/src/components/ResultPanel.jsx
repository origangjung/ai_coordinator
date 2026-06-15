import { Shirt, Sparkles, TriangleAlert } from 'lucide-react';

export function ResultPanel({ result, status, error }) {
  if (error) {
    return (
      <aside className="result-panel centered">
        <TriangleAlert size={34} />
        <h2>분석 실패</h2>
        <p>{error}</p>
      </aside>
    );
  }

  if (!result) {
    return (
      <aside className="result-panel empty">
        <Sparkles size={34} />
        <h2>{status === 'done' ? '결과가 없습니다.' : '촬영 후 결과를 보여드릴게요'}</h2>
        <p>자세를 맞추면 5초 동안 자동 촬영하고, 분석 결과를 이 화면에 표시합니다.</p>
      </aside>
    );
  }

  if (!result.ready) {
    return (
      <aside className="result-panel result-panel-active">
        <TriangleAlert size={34} />
        <h2>전신이 보이게 다시 촬영해 주세요</h2>
        <p>{result.feedback}</p>
        <p className="hint">{result.recommendation}</p>
      </aside>
    );
  }

  return (
    <aside className="result-panel result-panel-active">
      <div className="result-screen-header">
        <div>
          <p className="eyebrow">{result.persona || '기본 코디 분석'}</p>
          <h1>분석 결과</h1>
        </div>
      </div>

      <div className="score-block">
        <div className="score-ring" style={{ '--score': `${result.score * 3.6}deg` }}>
          <span>{result.score}</span>
        </div>
        <div>
          <h2>{result.style}</h2>
          <p>{result.ai_summary || result.message}</p>
        </div>
      </div>

      <div className="items-grid">
        <ClothingItem title="상의" item={result.top} />
        <ClothingItem title="하의" item={result.bottom} />
      </div>

      <section className="advice-section">
        <h3>평가</h3>
        <p>{result.feedback}</p>
      </section>

      <section className="advice-section">
        <h3>추천</h3>
        <p>{result.recommendation}</p>
      </section>
    </aside>
  );
}

function ClothingItem({ title, item }) {
  const fallback = { type: '인식 안 됨', color: '정보 없음', hex: '#9aa4af' };
  const safeItem = item || fallback;

  return (
    <article className="clothing-item">
      <div className="item-icon">
        <Shirt size={20} />
      </div>
      <div>
        <span>{title}</span>
        <strong>{safeItem.type}</strong>
        <small>{safeItem.color}</small>
      </div>
      <i style={{ background: safeItem.hex || '#9aa4af' }} aria-hidden="true" />
    </article>
  );
}
