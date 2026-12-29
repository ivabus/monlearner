import {ChartColumn, ChartLine, ChartLinePoints, ChevronDown, ChevronUp, CopyPicture, Cup, Gear, Link, ListCheck, Picture, Target, TriangleExclamation} from '@gravity-ui/icons';
import {AsideHeader} from '@gravity-ui/navigation';
import {Button, Card, Icon, Text, TextInput} from '@gravity-ui/uikit';

const annotationSections = [
  {id: 'dashboard', href: '/dashboard', label: 'Обзор', icon: ChartColumn},
  {id: 'annotation', href: '/', label: 'Разметка', icon: Picture, inline: true},
  {id: 'import-review', href: '/import-review', label: 'Лента рекомендаций', icon: ListCheck},
  {id: 'url-feed', href: '/url-feed', label: 'По URL', icon: Link},
  {id: 'arena', href: '/arena', label: 'Арена', icon: Cup},
  {id: 'map', href: '/?view=map', label: 'Карта оценок', icon: ChartLinePoints, inline: true},
  {id: 'axis-view', href: '/?view=axis', label: 'Вид оси', icon: ChartLine, inline: true},
];
const reviewSections = [
  {id: 'similar', href: '/similar', label: 'Похожие изображения', icon: CopyPicture},
  {id: 'outliers', href: '/outliers', label: 'Выбросы модели', icon: TriangleExclamation},
  {id: 'import-outliers', href: '/import-outliers', label: 'Выбросы рекомендаций', icon: ListCheck},
  {id: 'inference', href: '/inference', label: 'Инференс', icon: Target},
  {id: 'training', href: '/training', label: 'Модели и обучение', icon: Gear},
];

export function AppLayout({page, children}) {
  const active = page === 'index' ? 'annotation' : page;
  const menuItem = ({id, href, label, icon, inline}) => ({
    id,
    href,
    icon,
    title: label,
    className: 'app-section-link',
    current: page !== 'index' && active === id,
    menuItemAriaProps: {
      'aria-controls': inline && page === 'index' ? id : undefined,
      'aria-current': active === id ? 'page' : undefined,
    },
  });
  return (
    <AsideHeader
      className="app-layout"
      logo={{text: 'MonLearner', icon: Target, href: '/'}}
      compact={false}
      menuDensity="compact"
      menuOverflow="scroll"
      collapseTitle="Свернуть меню"
      expandTitle="Развернуть меню"
      collapseButtonWrapper={(button) => (
        <span className="sidebar-collapse-wrap" data-sidebar-collapse-wrap="">
          {button}
        </span>
      )}
      menuItems={[
        ...annotationSections.map(menuItem),
        {id: 'review-divider', type: 'divider', title: ''},
        ...reviewSections.map(menuItem),
      ]}
      renderFooter={() => (
        <div className="sidebar-footer">
          <button
            type="button"
            className="sfw-toggle"
            data-sfw-toggle=""
            aria-pressed="false"
            title="Глобальный SFW: показывать только rating:general на всех страницах"
          >
            <span className="sfw-toggle-track" aria-hidden="true">
              <span className="sfw-toggle-thumb"></span>
            </span>
            <span className="sfw-toggle-label">Только SFW</span>
            <span className="sfw-toggle-state" data-sfw-state="">выкл</span>
          </button>
          <a className="checkpoint-badge" data-active-checkpoint="" href="/training" aria-live="polite">
            Проверяю модель импорта…
          </a>
        </div>
      )}
      renderContent={() => children}
    />
  );
}

export function Action({children, className = '', size = 'm', view, icon, ...props}) {
  const primary = className.split(' ').includes('primary');
  return (
    <Button className={className} size={size} view={view ?? (primary ? 'action' : 'normal')} {...props}>
      {icon && <Icon data={icon} />}
      {children != null && <span data-action-label="">{children}</span>}
    </Button>
  );
}

export function Panel({className = '', ...props}) {
  return <Card className={`panel ${className}`} view="outlined" size="l" {...props} />;
}

export function PageToolbar({title, titleId, description, children}) {
  return (
    <header className="page-toolbar">
      <div>
        <Text as="h1" id={titleId} variant="header-2">{title}</Text>
        {description}
      </div>
      {children}
    </header>
  );
}

export function ReloadModels() {
  return (
    <div className="model-reload" data-model-reload="">
      <div className="actions">
        <Action type="button" data-runtime-deploy="">Загрузить модели</Action>
        <Action type="button" data-runtime-restart="">Перезапустить рантайм</Action>
      </div>
      <span className="status" role="status" hidden></span>
    </div>
  );
}

export function Field({id, name, type, placeholder, defaultValue, autoComplete, autoFocus, readOnly, disabled, icon, ...controlProps}) {
  return (
    <TextInput
      size="l"
      id={id}
      name={name}
      type={type}
      placeholder={placeholder}
      defaultValue={defaultValue}
      autoComplete={autoComplete}
      autoFocus={autoFocus}
      readOnly={readOnly}
      disabled={disabled}
      startContent={icon ? <Icon data={icon} size={16} className="field-icon" /> : undefined}
      controlProps={controlProps}
    />
  );
}

export function ScoreField({disabled, ...props}) {
  return (
    <span className="score-field">
      <Field type="number" min="-10" max="10" step="any" disabled={disabled} {...props} />
      <span className="score-steps">
        <button type="button" className="score-step" data-score-step="1" tabIndex={-1}
                aria-label="Увеличить оценку на 1" disabled={disabled}>
          <Icon data={ChevronUp} size={12} />
        </button>
        <button type="button" className="score-step" data-score-step="-1" tabIndex={-1}
                aria-label="Уменьшить оценку на 1" disabled={disabled}>
          <Icon data={ChevronDown} size={12} />
        </button>
      </span>
    </span>
  );
}

export function SelectField({children, hidden, ...props}) {
  return (
    <span className="select-field" hidden={hidden}>
      <select {...props}>{children}</select>
      <Icon data={ChevronDown} size={14} />
    </span>
  );
}
