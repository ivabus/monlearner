import {watch} from 'node:fs';
import {copyFile, mkdtemp, mkdir, readdir, rename, rm, writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {build, context} from 'esbuild';

const started = performance.now();
const watching = process.argv.includes('--watch');
const minify = process.argv.includes('--minify');
const require = createRequire(import.meta.url);
const webDir = dirname(fileURLToPath(import.meta.url));
const clientDir = join(webDir, 'client');
const scripts = (await readdir(clientDir)).filter(file => file.endsWith('.ts') && !file.endsWith('.d.ts'));
const temporaryDir = await mkdtemp(join(webDir, '.build-'));
const staticDir = join(webDir, 'dist');
const output = watching ? staticDir : join(temporaryDir, 'dist');
const gravityDir = join(output, 'gravity');
const renderer = join(temporaryDir, 'components.cjs');

const clientOptions = {
  entryPoints: scripts.map(file => join(clientDir, file)),
  outdir: output,
  format: 'esm',
  platform: 'browser',
  tsconfig: join(clientDir, 'tsconfig.json'),
  minify,
};

const rendererOptions = {
  entryPoints: [join(webDir, 'render.jsx')],
  outfile: renderer,
  bundle: true,
  format: 'cjs',
  platform: 'node',
  mainFields: ['module', 'main'],
  external: ['react', 'react-dom'],
  jsx: 'automatic',
  minify,
};

function logTime(label, start, failed = false) {
  const elapsed = (performance.now() - start).toFixed(1);
  console.log(`[build] ${label}${failed ? ' failed' : ''} in ${elapsed} ms`);
}

async function renderPages(rendererContext) {
  if (rendererContext) await rendererContext.rebuild();
  else await build(rendererOptions);

  // The bundle is replaced in place. Load the new JSX on every rebuild.
  delete require.cache[renderer];
  const pages = require(renderer).renderPages();
  await rename(join(temporaryDir, 'components.css'), join(gravityDir, 'components.css'));
  await Promise.all(pages.map(([name, markup]) => writeFile(join(output, `${name}.html`), markup)));
}

function buildStyles() {
  return build({
    entryPoints: [join(webDir, 'styles.css')],
    outdir: gravityDir,
    bundle: true,
    assetNames: 'fonts/[name]',
    loader: {'.woff': 'file', '.woff2': 'file'},
    minify,
  });
}

function stylesheet(source, destination) {
  const input = join(webDir, source);
  const outfile = join(output, destination);
  return minify ? build({entryPoints: [input], outfile, minify}) : copyFile(input, outfile);
}

function staticJobs(rendererContext) {
  const render = () => renderPages(rendererContext);
  return new Map([
    ['components.jsx', render],
    ['render.jsx', render],
    ['styles.css', buildStyles],
    ['site.css', () => stylesheet('site.css', 'style.css')],
    ['arena.css', () => stylesheet('arena.css', 'arena.css')],
  ]);
}

async function publish() {
  const previous = join(temporaryDir, 'previous');
  let hadPrevious = true;
  try {
    await rename(staticDir, previous);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    hadPrevious = false;
  }
  try {
    await rename(output, staticDir);
  } catch (error) {
    if (hadPrevious) await rename(previous, staticDir);
    throw error;
  }
}

async function watchSources() {
  const watchers = [];
  const contexts = [];
  let timer;
  let queue = Promise.resolve();
  try {
    const client = await context({
      ...clientOptions,
      plugins: [{
        name: 'client-timing',
        setup(builder) {
          let start;
          builder.onStart(() => { start = performance.now(); });
          builder.onEnd(result => logTime('client', start, result.errors.length > 0));
        },
      }],
    });
    contexts.push(client);
    const rendererContext = await context(rendererOptions);
    contexts.push(rendererContext);
    const jobs = staticJobs(rendererContext);
    const pending = new Set(jobs.values());

    // Serialize batches so changes during a render cannot overwrite newer output.
    function flush() {
      const batch = [...pending];
      pending.clear();
      queue = queue.then(async () => {
        const start = performance.now();
        const results = await Promise.allSettled(batch.map(job => job()));
        const errors = results.filter(result => result.status === 'rejected');
        // esbuild already prints diagnostics with source locations.
        for (const {reason} of errors) {
          if (!reason.errors?.length) console.error(reason);
        }
        logTime('HTML/CSS', start, errors.length > 0);
      });
    }

    function schedule(job) {
      pending.add(job);
      clearTimeout(timer);
      timer = setTimeout(flush, 80);
    }

    for (const dir of ['pages', 'screens']) {
      watchers.push(watch(join(webDir, dir), {recursive: true}, () => schedule(jobs.get('render.jsx'))));
    }
    // Watch the parent so editor saves that replace a file keep working.
    watchers.push(watch(webDir, (_, file) => {
      if (file == null) {
        for (const job of jobs.values()) schedule(job);
      } else if (jobs.has(file)) {
        schedule(jobs.get(file));
      }
    }));

    const stopped = new Promise(resolve => {
      process.once('SIGINT', resolve);
      process.once('SIGTERM', resolve);
    });
    await client.watch();
    flush();
    await stopped;
  } finally {
    clearTimeout(timer);
    for (const watcher of watchers) watcher.close();
    await queue;
    await Promise.all(contexts.map(ctx => ctx.dispose()));
  }
}

try {
  await mkdir(gravityDir, {recursive: true});
  if (watching) {
    await watchSources();
  } else {
    const jobs = new Set(staticJobs().values());
    await Promise.all([build(clientOptions), ...Array.from(jobs, job => job())]);
    await publish();
    logTime('web', started);
  }
} catch (error) {
  logTime('web', started, true);
  throw error;
} finally {
  await rm(temporaryDir, {recursive: true, force: true});
}
