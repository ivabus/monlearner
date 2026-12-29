import {Target} from '@gravity-ui/icons';
import {Provider} from '@gravity-ui/uikit';
import {getRootClassName} from '@gravity-ui/uikit/server';
import {renderToStaticMarkup} from 'react-dom/server';
import {AppLayout} from './components.jsx';

import * as index from './pages/index.jsx';
import * as dashboard from './pages/dashboard.jsx';
import * as similar from './pages/similar.jsx';
import * as outliers from './pages/outliers.jsx';
import * as importOutliers from './pages/import-outliers.jsx';
import * as importReview from './pages/import-review.jsx';
import * as urlFeed from './pages/url-feed.jsx';
import * as arena from './pages/arena.jsx';
import * as training from './pages/training.jsx';

import * as inference from './pages/inference.jsx';

const favicon = `data:image/svg+xml,${encodeURIComponent(renderToStaticMarkup(<Target color="#f9b38c" />))}`;

const pages = {'index': index, dashboard, similar, outliers, 'import-outliers': importOutliers, 'import-review': importReview, 'url-feed': urlFeed, arena, training, inference};

export function renderPages() {
  return Object.entries(pages).map(([name, {default: Page, title, script}]) => {
    const markup = renderToStaticMarkup(
      <html lang="ru" className={getRootClassName({theme: 'dark'})}>
        <head>
          <meta charSet="utf-8" />
          <meta name="viewport" content="width=device-width, initial-scale=1" />
          <meta name="theme-color" content="#221d22" />
          <title>{title}</title>
          <link rel="icon" type="image/svg+xml" href={favicon} />
          <link rel="stylesheet" href="/static/style.css" />
          <link rel="stylesheet" href="/static/gravity/components.css" />
          <link rel="stylesheet" href="/static/gravity/styles.css" />
          {name === 'arena' && <link rel="stylesheet" href="/static/arena.css" />}
          <script dangerouslySetInnerHTML={{__html: "try{if(localStorage.getItem('monlearner-sidebar-compact')==='1')document.documentElement.dataset.sidebarCompact='true';}catch{}"}} />
          <script type="module" src="/static/ui.js"></script>
          <script type="module" src={`/static/${script}.js`}></script>
        </head>
        <body>
          <Provider theme="dark" lang="ru">
            <AppLayout page={name}><Page /></AppLayout>
          </Provider>
        </body>
      </html>,
    );
    return [name, `<!doctype html>\n${markup}\n`];
  });
}
