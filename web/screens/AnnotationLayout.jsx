import {Icon, Text} from '@gravity-ui/uikit';
import {Picture} from '@gravity-ui/icons';
import {Panel} from '../components.jsx';

const annotationImageIds = {
  stage: 'stage', placeholder: 'placeholder', prompt: 'annotation-placeholder',
  image: 'image-link', meta: 'image-meta', name: 'filename', digest: 'md5', page: 'page',
};

export function AnnotationImagePanel({
  ids = annotationImageIds, label = 'Изображение', prompt, preview, reference, progress,
}) {
  return (
    <Panel className="image-panel" role="region" aria-label={label}>
      <div className="stage" id={ids.stage} aria-busy="false">
        <div id={ids.placeholder} className="file-placeholder">
          <Icon data={Picture} size={32} />
          <Text as="p" variant="body-2" id={ids.prompt}>{prompt}</Text>
        </div>
        <a id={ids.image} target="_blank" rel="noopener noreferrer" hidden>{preview}</a>
      </div>
      {reference}
      <div className="image-meta" id={ids.meta} hidden>
        <span id={ids.name} className="image-meta-name"></span>
        <code id={ids.digest} className="image-meta-digest"></code>
        {progress}
        <a id={ids.page} target="_blank" rel="noopener noreferrer" hidden>Открыть в monbooru</a>
      </div>
    </Panel>
  );
}

export function AnnotationControls({title, titleId, toolbar, children}) {
  return (
    <Panel className="rating-panel" role="complementary" aria-labelledby={titleId}>
      <div className="panel-heading">
        <Text as="h2" variant="subheader-2" id={titleId}>{title}</Text>
        {toolbar}
      </div>
      <div className="rating-body">{children}</div>
    </Panel>
  );
}
