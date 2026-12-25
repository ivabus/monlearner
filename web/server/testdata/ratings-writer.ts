import { Ratings } from "../storage.ts";

const worker = globalThis as unknown as {
  onmessage: (event: MessageEvent<{ dir: string; offset: number }>) => void;
  postMessage(value: string): void;
};

worker.onmessage = ({ data: { dir, offset } }) => {
  const store = new Ratings(dir);
  for (let i = 1; i <= 40; i++) {
    const image_id = String(offset + i), md5 = image_id.padStart(32, "0");
    const row = { image_id, md5, x: 1, y: 2, timestamp: "", phash: "" };
    store.saveOne(row);
    if (i % 2 === 0) store.update(rows => store.change(rows, [{ ...row, previous: row, x: 3 }]));
  }
  worker.postMessage("done");
};
