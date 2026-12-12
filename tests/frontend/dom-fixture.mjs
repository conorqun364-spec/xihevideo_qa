// Small DOM fixture for production render functions, without a browser or server.
export class Element {
  constructor(tag) {
    this.tagName = tag;
    this.children = [];
    this.dataset = {};
    this.attributes = {};
    this.style = { setProperty() {} };
    this.className = '';
    this.classList = { add: value => { this.className += ` ${value}`; } };
    this.disabled = false;
    this.value = '';
    this.content = '';
  }
  set textContent(value) { this.content = String(value); this.children = []; }
  get textContent() { return this.content + this.children.map(child => child.textContent).join(''); }
  setAttribute(key, value) { this.attributes[key] = value; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.content = ''; this.children = children; }
  addEventListener() {}
}

export const document = { createElement: tag => new Element(tag) };
export function descendants(element) {
  return element.children.flatMap(child => [child, ...descendants(child)]);
}
