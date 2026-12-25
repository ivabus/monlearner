export function ScorePlane({id, hintId}) {
  return (
    <div className="plot" id={id} role="group" aria-label="Плоскость оценки X/Y"
         aria-describedby={hintId} aria-disabled="true" tabIndex={0}>
      <span className="tick y-top" aria-hidden="true">+10</span>
      <span className="tick y-middle" aria-hidden="true">0</span>
      <span className="tick y-bottom" aria-hidden="true">−10</span>
      <span className="tick x-left" aria-hidden="true">−10</span>
      <span className="tick x-middle" aria-hidden="true">0</span>
      <span className="tick x-right" aria-hidden="true">+10</span>
      <span className="selection-ray human-ray" aria-hidden="true" hidden></span>
      <span className="point model-point" aria-hidden="true" hidden></span>
      <span className="point human-point" aria-hidden="true" hidden></span>
    </div>
  );
}
