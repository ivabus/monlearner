import {copyFile, mkdtemp, mkdir, readdir, rename, rm, writeFile} from 'node:fs/promises';
import {dirname, join} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {build} from 'esbuild';

const webDir = dirname(fileURLToPath(import.meta.url));
const clientDir = join(webDir, 'client');
const temporaryDir = await mkdtemp(join(webDir, '.build-'));
const output = join(temporaryDir, 'dist');
const staticDir = join(webDir, 'dist');
const gravityDir = join(output, 'gravity');

try {
  const renderer = join(temporaryDir, 'components.cjs');
  const scripts = (await readdir(clientDir)).filter(file => file.endsWith('.ts') && !file.endsWith('.d.ts'));
  await Promise.all([
    build({
      entryPoints: [join(webDir, 'render.jsx')],
      outfile: renderer,
      bundle: true,
      format: 'cjs',
      platform: 'node',
      mainFields: ['module', 'main'],
      external: ['react', 'react-dom'],
      jsx: 'automatic',
      minify: false,
    }),
    build({
      entryPoints: [join(webDir, 'styles.css')],
      outdir: gravityDir,
      bundle: true,
      assetNames: 'fonts/[name]',
      loader: {'.woff': 'file', '.woff2': 'file'},
      minify: true,
    }),
    build({
      entryPoints: scripts.map(file => join(clientDir, file)),
      outdir: output,
      format: 'esm',
      platform: 'browser',
      tsconfig: join(clientDir, 'tsconfig.json'),
    }),
  ]);

  const {default: {renderPages}} = await import(pathToFileURL(renderer).href);
  const pages = renderPages();
  await mkdir(gravityDir, {recursive: true});
  await rename(join(temporaryDir, 'components.css'), join(gravityDir, 'components.css'));
  await Promise.all([
    copyFile(join(webDir, 'site.css'), join(output, 'style.css')),
    copyFile(join(webDir, 'arena.css'), join(output, 'arena.css')),
    ...pages.map(([name, markup]) => writeFile(join(output, `${name}.html`), markup)),
  ]);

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
} finally {
  await rm(temporaryDir, {recursive: true, force: true});
}
