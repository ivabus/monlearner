// Private entry point of requests.py, never used by `deno task serve`.
import { Router } from "../server/http.ts";
import { createApp } from "../server/main.ts";
import { options } from "../server/options.ts";

const routes: string[] = [];
const register = Router.prototype.add;
Router.prototype.add = function (method, path, handler) {
  const key = `${method} ${path}`;
  routes.push(key);
  register.call(this, method, path, async (ctx) => {
    const response = await handler(ctx);
    response.headers.set("X-Bench-Route", key);
    return response;
  });
};
const app = createApp(options(Deno.args));
const server = Deno.serve({
  hostname: "127.0.0.1",
  port: 0,
  onListen: ({ port }) => console.log(JSON.stringify({ port, routes })),
}, app.fetch);
Deno.addSignalListener("SIGTERM", () => void server.shutdown());
try {
  await server.finished;
} finally {
  await app.close();
}
