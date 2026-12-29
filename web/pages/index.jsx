import {ArrowDownToLine, Xmark} from '@gravity-ui/icons';
import {Icon, Text} from '@gravity-ui/uikit';
import {Action, Field} from '../components.jsx';
import {Annotation} from '../screens/Annotation.jsx';
import {RatingMap} from '../screens/RatingMap.jsx';
import {AxisView} from '../screens/AxisView.jsx';

export const title = 'MonLearner';
export const script = 'app';

export default function Page() {
  return (
    <>
      <main className="shell" aria-label="MonLearner">
        <Annotation />
        <RatingMap />
        <AxisView />
        <footer className="session-footer">
          <p id="status" className="session-status" role="status"></p>
          <Action id="map-settings" type="button" view="outlined" hidden>Настройки monbooru</Action>
          <span id="saved-count" aria-live="polite"></span>
          <span className="session-queue" id="annotation-queue" role="status" hidden></span>
          <a id="download" href="/ratings.csv" download hidden>
            <Icon data={ArrowDownToLine} size={16} /> Скачать CSV monbooru
          </a>
        </footer>
      </main>

      <dialog id="source-dialog" aria-labelledby="source-heading">
        <form id="source-form">
          <div className="dialog-heading">
            <Text as="h2" variant="subheader-2" id="source-heading">Подключение к monbooru</Text>
            <Action id="close-source" type="button" aria-label="Закрыть" view="flat-secondary" icon={Xmark} />
          </div>
          <label htmlFor="url">Адрес monbooru</label>
          <Field id="url" type="url" placeholder="http://127.0.0.1:8455" required autoFocus maxLength={2048} />
          <label htmlFor="token">API-токен</label>
          <Field id="token" type="password" autoComplete="off" maxLength={2048} />
          <p className="plot-hint">Для просмотра нужен доступ на чтение. Для решений об импорте нужны права на изменение тегов и запись в default.</p>
          <label htmlFor="gallery">Галереи</label>
          <Field id="gallery" type="text" placeholder="Активная галерея" readOnly />
          <p className="status" id="source-error" role="alert"></p>
          <Action id="connect" className="primary" type="submit">Подключить</Action>
        </form>
      </dialog>

      <dialog id="axes-dialog" aria-labelledby="axes-heading">
        <form id="axes-form">
          <div className="dialog-heading">
            <Text as="h2" variant="subheader-2" id="axes-heading">Названия шкал</Text>
            <Action id="close-axes" type="button" aria-label="Закрыть" view="flat-secondary" icon={Xmark} />
          </div>
          <label htmlFor="axis-x">Горизонтальная шкала X</label>
          <Field id="axis-x" type="text" maxLength={48} placeholder="X" autoFocus />
          <label htmlFor="axis-y">Вертикальная шкала Y</label>
          <Field id="axis-y" type="text" maxLength={48} placeholder="Y" />
          <p className="status" id="axes-error" role="alert"></p>
          <Action id="save-axes" className="primary" type="submit">Сохранить названия</Action>
        </form>
      </dialog>
    </>
  );
}
