import type { Point } from "./contracts.js";

const stepDirection: Partial<Record<string, [number, number]>> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
const score = (value: number) => Math.round(Math.max(-10, Math.min(10, value)) * 100) / 100;

function renderPoint(point: Point | null, marker: HTMLElement, ray?: HTMLElement | null) {
  const visible = Number.isFinite(point?.x) && Number.isFinite(point?.y);
  marker.hidden = !visible;
  if (ray) ray.hidden = !visible;
  if (!point || !visible) return;

  const scale = Math.max(1, Math.abs(point.x) / 10, Math.abs(point.y) / 10);
  const x = point.x / scale;
  const y = point.y / scale;
  marker.style.left = `${(x + 10) * 5}%`;
  marker.style.top = `${(10 - y) * 5}%`;
  if (ray) {
    ray.style.width = `${Math.hypot(x, y) * 5}%`;
    ray.style.transform = `translateY(-50%) rotate(${Math.atan2(-y, x)}rad)`;
  }
}

interface ScorePlaneActions {
  getPoint(): Point | null;
  change(point: Point, continuingDrag?: boolean): void;
  submit(): void;
}

export function createScorePlane(plot: HTMLElement, { getPoint, change, submit }: ScorePlaneActions) {
  const editedMarker = plot.querySelector<HTMLElement>(".human-point")!;
  const editedRay = plot.querySelector<HTMLElement>(".human-ray");
  const forecastMarker = plot.querySelector<HTMLElement>(".model-point")!;
  let frame: number | null = null;
  let pendingPoint: Point;

  const editable = () => plot.getAttribute("aria-disabled") === "false";
  const dragging = (event: PointerEvent) => editable() && plot.hasPointerCapture(event.pointerId);

  function fromPointer(event: PointerEvent): Point {
    const rect = plot.getBoundingClientRect();
    return {
      x: score((event.clientX - rect.left - plot.clientLeft) / plot.clientWidth * 20 - 10),
      y: score(10 - (event.clientY - rect.top - plot.clientTop) / plot.clientHeight * 20),
    };
  }

  plot.addEventListener("pointerdown", event => {
    if (!editable() || event.button !== 0 || !event.isPrimary) return;
    plot.focus({ preventScroll: true });
    plot.setPointerCapture(event.pointerId);
    change(fromPointer(event));
  });
  plot.addEventListener("pointermove", event => {
    if (!dragging(event)) return;
    pendingPoint = fromPointer(event);
    if (frame === null) {
      frame = requestAnimationFrame(() => {
        frame = null;
        if (editable()) change(pendingPoint, true);
      });
    }
  });
  plot.addEventListener("pointerup", event => {
    if (dragging(event)) change(fromPointer(event), true);
  });
  plot.addEventListener("lostpointercapture", () => {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
  });
  plot.addEventListener("keydown", event => {
    if (!editable() || event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === "Enter") {
      event.preventDefault();
      submit();
      return;
    }
    const direction = stepDirection[event.key];
    if (!direction) return;
    event.preventDefault();
    const point = getPoint();
    const step = event.shiftKey ? 1 : 0.1;
    change({
      x: direction[0] ? score((point?.x ?? 0) + direction[0] * step) : point?.x ?? 0,
      y: direction[1] ? score((point?.y ?? 0) + direction[1] * step) : point?.y ?? 0,
    });
  });

  return {
    setDisabled(disabled: boolean) {
      plot.setAttribute("aria-disabled", String(disabled));
      plot.tabIndex = disabled ? -1 : 0;
    },
    render(edited: Point | null, forecast: Point | null) {
      renderPoint(forecast, forecastMarker);
      renderPoint(edited, editedMarker, editedRay);
    },
  };
}
