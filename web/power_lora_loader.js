// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 LordLocksley.
import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

// Chromium normally fades the spin buttons until focus and extends them into the padding.
const rowStyle = document.createElement("style");
rowStyle.textContent = `
  .lokken-lora-row > button, .lokken-lora-row > input {
    box-sizing: border-box;
    height: 26px;
    margin-block: 0;
  }
  .lokken-lora-row > button {
    line-height: 18px;
  }
  .lokken-lora-row > button.lokken-move {
    font-size: 16px;
  }
  input.lokken-lora-strength[type="number"] {
    width: 80px;
    padding: 3px 4px 3px 6px;
    border: 1px solid #7776;
    border-radius: 5px;
    background: var(--comfy-input-bg, #222);
    color: inherit;
  }
  input.lokken-lora-strength[type="number"]::-webkit-inner-spin-button {
    opacity: 1;
    margin: 0;
    height: 18px;
    cursor: pointer;
  }
`;
document.head.append(rowStyle);

function chooseFile(select) {
  const dialog = document.createElement("dialog");
  dialog.style.cssText = "width:min(640px,90vw);border:1px solid #666;border-radius:10px;padding:16px;background:var(--comfy-menu-bg,#252525);color:var(--input-text,#eee)";
  dialog.setAttribute("aria-label", "Select LoRA");
  dialog.innerHTML = `
    <form style="display:grid;gap:10px">
      <input type="search" autofocus placeholder="Search LoRAs by file or folder" aria-label="Search LoRAs">
      <select aria-label="LoRA files" size="14" style="width:100%;max-height:50vh"></select>
      <div role="status">Loading LoRAs…</div>
      <div style="display:flex;justify-content:end;gap:10px">
        <button type="button">Cancel</button><button disabled>Select</button>
      </div>
    </form>`;
  const field = dialog.querySelector("input");
  const list = dialog.querySelector("select");
  const status = dialog.querySelector('[role="status"]');
  const [cancel, submit] = dialog.querySelectorAll("button");
  const choose = () => {
    if (!list.value) return;
    dialog.close();
    select(list.value);
  };
  dialog.querySelector("form").onsubmit = event => {
    event.preventDefault();
    choose();
  };
  list.ondblclick = choose;
  cancel.onclick = () => dialog.close();
  dialog.onclose = () => dialog.remove();
  document.body.append(dialog);
  dialog.showModal();
  api.fetchApi("/models/loras").then(response => {
    if (!response.ok) throw new Error();
    return response.json();
  }).then(names => {
    field.oninput = () => {
      const terms = field.value.toLowerCase().trim().split(/\s+/);
      const matches = names.filter(name => terms.every(t => name.toLowerCase().includes(t)));
      list.replaceChildren(...matches.map(name => new Option(name, name)));
      list.selectedIndex = matches.length ? 0 : -1;
      submit.disabled = !matches.length;
      status.textContent = matches.length ? matches.length + " matches" : "No matching LoRAs";
    };
    field.oninput();
  }).catch(() => { status.textContent = "Could not read the ComfyUI LoRA folder list."; });
}

// A single string keeps workflow, copy/paste and API order independent of row count.
function createStack(node, name) {
  const root = document.createElement("div");
  root.style.cssText = "display:flex;flex-direction:column;gap:5px;padding:4px 8px;box-sizing:border-box;overflow:hidden;font:13px sans-serif;color:var(--input-text,#eee)";
  const header = document.createElement("div");
  header.style.cssText = "display:flex;align-items:center;gap:5px";
  const list = document.createElement("div");
  list.style.cssText = "overflow:auto;flex:1;min-height:0";
  root.append(header, list);
  let rows = [];
  const widget = node.addDOMWidget(name, "LOKKEN_LORA_STACK", root, {
    serialize: true,
    getMinHeight: () => 92,
    getValue: () => JSON.stringify(rows),
    setValue(value) {
      rows = JSON.parse(value || "[]");
      render();
    },
  });
  function change(edit) {
    const previous = widget.value;
    node.graph?.beforeChange(node);
    edit();
    render();
    widget.callback?.(widget.value);
    node.onWidgetChanged?.(name, widget.value, previous, widget);
    node.graph?.afterChange(node);
    node.setDirtyCanvas(true, true);
  }
  function button(label, title, action) {
    const el = document.createElement("button");
    el.type = "button";
    el.textContent = label;
    el.title = title;
    el.setAttribute("aria-label", title);
    el.style.cssText = "min-width:24px;padding:3px 6px;border:1px solid #7776;border-radius:5px;background:var(--comfy-input-bg,#222);color:inherit;cursor:pointer";
    el.onclick = action;
    return el;
  }
  function toggle(label, checked, action) {
    const el = document.createElement("input");
    el.type = "checkbox";
    el.title = label;
    el.setAttribute("aria-label", label);
    el.checked = checked;
    el.onchange = () => change(() => action(el.checked));
    return el;
  }
  function render() {
    const active = rows.filter(r => r.on).length;
    const all = toggle("Toggle all", active > 0 && active === rows.length,
      on => rows.forEach(row => { row.on = on; }));
    all.indeterminate = active > 0 && active < rows.length;
    all.disabled = !rows.length;
    const add = button("+ Add LoRA", "Add LoRA", () => chooseFile(lora => {
      change(() => rows.push({on: true, lora, strength: 1}));
      list.scrollTop = list.scrollHeight;
    }));
    add.style.marginLeft = "auto";
    header.replaceChildren(all, document.createTextNode(
      rows.length ? active + " / " + rows.length + " enabled" : "No LoRAs"), add);
    list.replaceChildren(...rows.map((row, i) => {
      const line = document.createElement("div");
      line.className = "lokken-lora-row";
      line.style.cssText = "display:flex;align-items:center;gap:4px;margin-bottom:4px";
      const on = toggle("Enable " + row.lora, row.on, value => { row.on = value; });
      const file = button(row.lora, row.lora,
        () => chooseFile(value => change(() => { row.lora = value; })));
      file.style.cssText += ";flex:1;min-width:0;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;text-align:left";
      file.style.opacity = row.on ? "1" : "0.55";
      const strength = document.createElement("input");
      strength.type = "number";
      strength.step = "0.01";
      strength.value = row.strength;
      strength.setAttribute("aria-label", "Strength for " + row.lora);
      strength.className = "lokken-lora-strength";
      strength.onchange = () => {
        if (Number.isFinite(strength.valueAsNumber)) {
          change(() => { row.strength = strength.valueAsNumber; });
        } else strength.value = row.strength;
      };
      strength.onkeydown = event => {
        event.stopPropagation();
        if (event.key === "Enter") strength.blur();
      };
      const move = j => change(() => { [rows[i], rows[j]] = [rows[j], rows[i]]; });
      const up = button("↑", "Move up", () => move(i - 1));
      const down = button("↓", "Move down", () => move(i + 1));
      up.className = down.className = "lokken-move";
      up.disabled = i === 0;
      down.disabled = i === rows.length - 1;
      line.append(on, file, strength, up, down,
        button("×", "Remove " + row.lora, () => change(() => rows.splice(i, 1))));
      return line;
    }));
  }
  render();
  return { widget, minWidth: 340, minHeight: 200 };
}

app.registerExtension({
  name: "Lokken.PowerLoraLoader",
  getCustomWidgets() {
    return { LOKKEN_LORA_STACK: createStack };
  },
});
