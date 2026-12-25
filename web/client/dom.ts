export function get(id: string): HTMLElement;
export function get<Tag extends keyof HTMLElementTagNameMap>(id: string, tag: Tag): HTMLElementTagNameMap[Tag];
export function get(id: string, tag?: keyof HTMLElementTagNameMap): HTMLElement {
  const element = document.getElementById(id);
  if (!element || (tag && element.localName !== tag)) {
    throw new Error(`Ожидаемый элемент #${id}${tag ? ` (${tag})` : ""} отсутствует.`);
  }
  return element;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
