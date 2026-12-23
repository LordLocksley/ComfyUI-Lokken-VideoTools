// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 LordLocksley.
import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

const startFolder = "ComfyUI/output/video/";
const extensions = "webm,mp4,mkv,gif,mov";
const cleanPath = value => String(value ?? "").trim().replace(/^"|"$/g, "").replaceAll("\\", "/");

function parent(path) {
  const end = path.lastIndexOf("/");
  return end < 0 ? "./" : path.slice(0, end + 1);
}

// Browse on the ComfyUI host. A browser file input would upload a second copy.
function browse(current, select) {
  const dialog = document.createElement("dialog");
  dialog.setAttribute("aria-label", "Choose a source video");
  dialog.style.cssText = "width:min(580px,90vw);border:1px solid #666;border-radius:10px;padding:18px;background:var(--comfy-menu-bg,#252525);color:var(--input-text,#eee)";
  dialog.innerHTML = `
    <strong>Choose a video on the ComfyUI server</strong>
    <form style="display:flex;gap:6px;margin:12px 0">
      <button type="button" title="Parent folder">Up</button>
      <input aria-label="Folder" style="flex:1;min-width:0" autocomplete="off" spellcheck="false">
      <button>Go</button>
    </form>
    <select aria-label="Folders and videos" size="14" style="width:100%;max-height:48vh"></select>
    <div role="status" style="font-size:13px;margin:10px 0"></div>
    <div style="display:flex;gap:8px;justify-content:end">
      <button type="button">Cancel</button><button type="button">Open</button>
    </div>`;
  const [up, , cancel, open] = dialog.querySelectorAll("button");
  const field = dialog.querySelector("input");
  const list = dialog.querySelector("select");
  const status = dialog.querySelector('[role="status"]');
  let directory;

  async function visit(path) {
    const folder = cleanPath(path || "./").replace(/\/?$/, "/");
    directory = field.value = folder;
    list.replaceChildren();
    status.textContent = "Reading folder…";
    try {
      const response = await api.fetchApi("/vhs/getpath?" + new URLSearchParams({ path: folder, extensions }));
      if (!response.ok) throw new Error();
      const names = await response.json();
      if (directory !== folder || !dialog.open) return;
      const folders = names.filter(name => name.endsWith("/")).sort();
      const videos = names.filter(name => !name.endsWith("/")).reverse();
      list.replaceChildren(...folders.concat(videos).map(name => new Option(name, name)));
      list.selectedIndex = -1;
      status.textContent = names.length
        ? "Double-click to open. To switch drives, enter a folder such as G:/ and press Go."
        : "Empty or inaccessible folder. Enter another folder, such as G:/, and press Go.";
    } catch {
      if (directory === folder) status.textContent = "Cannot browse. Check VideoHelperSuite or paste a file path directly on the node.";
    }
  }

  function choose() {
    const name = list.value;
    if (!name) return;
    if (name.endsWith("/")) return visit(directory + name);
    dialog.close();
    select(directory + name);
  }

  dialog.querySelector("form").onsubmit = event => {
    event.preventDefault();
    visit(field.value);
  };
  up.onclick = () => {
    if (/^(?:[a-z]:)?\/$/i.test(directory)) return;
    visit(/^(?:\.\.?\/)+$/.test(directory) ? directory + "../" : parent(directory.slice(0, -1)));
  };
  cancel.onclick = () => dialog.close();
  open.onclick = list.ondblclick = choose;
  list.onkeydown = event => {
    if (event.key === "Enter") {
      event.preventDefault();
      choose();
    }
  };
  dialog.onclose = () => dialog.remove();
  document.body.append(dialog);
  dialog.showModal();
  visit(current ? parent(current) : startFolder);
  field.focus();
}

function installPicker(node) {
  const path = node.widgets.find(w => w.name === "path");
  let player;
  let compactHeight;
  const browseButton = node.addWidget("button", "Browse…", null, () => {
    browse(cleanPath(path.value), value => {
      node.graph?.beforeChange();
      path.value = value;
      path.callback?.(value);
      node.graph?.afterChange();
      node.setDirtyCanvas(true, true);
    });
  }, { serialize: false });
  const preview = node.addWidget("toggle", "Preview", false, refresh, { serialize: false });
  // The prompt checks options.serialize and the workflow checks widget.serialize.
  browseButton.serialize = preview.serialize = false;

  function stop() {
    if (!player) return;
    player.video.onloadedmetadata = player.video.onerror = null;
    player.video.pause();
    player.video.removeAttribute("src");
    player.video.load();
    node.removeWidget(player.widget);
    node.setSize([node.size[0], compactHeight]);
    player = null;
  }

  function refresh() {
    stop();
    if (!preview.value) return;
    const filename = cleanPath(path.value);
    const box = document.createElement("div");
    box.style.cssText = "color:#ddd;text-align:center;overflow:hidden";
    const video = document.createElement("video");
    video.style.cssText = "width:100%;height:100%;object-fit:contain;background:#111";
    video.muted = video.loop = video.controls = video.autoplay = video.playsInline = true;
    compactHeight = node.size[1];
    let height = 54;
    const widget = node.addDOMWidget("player", "preview", box, {
      serialize: false, hideOnZoom: false,
      getMinHeight: () => height, getMaxHeight: () => height,
    });
    widget.serialize = false;
    player = { video, widget };
    function resize(h) {
      height = h;
      node.setSize([node.size[0], compactHeight + h + 8]);
      node.setDirtyCanvas(true, true);
    }
    resize(height);
    if (!filename || filename.endsWith("/") || filename.includes("://")) {
      box.textContent = "Choose a local video to preview.";
      return;
    }
    video.onloadedmetadata = () => resize(Math.min(760, Math.ceil((node.size[0] - 20) * video.videoHeight / video.videoWidth)));
    video.onerror = () => {
      box.textContent = "Preview unavailable. Check the path, VideoHelperSuite and FFmpeg.";
      resize(54);
    };
    box.append(video);
    video.src = api.apiURL("/vhs/viewvideo?" + new URLSearchParams({
      filename, type: "path", format: "video", force_size: "432x?",
    }));
  }

  const originalCallback = path.callback;
  path.callback = function (...args) {
    originalCallback?.apply(this, args);
    refresh();
  };
  const serialize = node.onSerialize;
  node.onSerialize = function (data) {
    serialize?.call(this, data);
    if (player) data.size[1] = compactHeight;
  };
  const removed = node.onRemoved;
  node.onRemoved = function (...args) {
    stop();
    return removed?.apply(this, args);
  };
}

app.registerExtension({
  name: "Lokken.VideoFilePicker",
  nodeCreated(node) {
    if (node.comfyClass === "LokkenVideoFilePicker") installPicker(node);
  },
});
