import { phashPairs } from "./similar.ts";

const worker = globalThis as unknown as {
  onmessage: (event: MessageEvent<Parameters<typeof phashPairs>>) => void;
  postMessage(value: ReturnType<typeof phashPairs>): void;
};
worker.onmessage = ({ data }) => {
  worker.postMessage(phashPairs(...data));
};
