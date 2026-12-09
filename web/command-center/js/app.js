"use strict";

const MAP_CENTER = [-7.4245, 109.2302];
const MAP_ZOOM = 14;

/* Free, keyless OpenStreetMap default (dark-styled via CSS tile-pane filter).
   Stadia and MapTiler remain available via ?tiles=stadia or ?tiles=maptiler. */
const FREE_KEYS = {
  maptiler: "",
  stadia: "",
};

const TILE_PROVIDERS = {
  osm: {
    url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    subdomains: "",
    maxZoom: 19,
    attr: "&copy; OpenStreetMap contributors",
  },
  stadia: {
    url: "https://tiles.stadiamaps.com/tiles/alidade_smooth_dark/{z}/{x}/{y}{r}.png",
    subdomains: "",
    maxZoom: 20,
    attr: '&copy; <a href="https://stadiamaps.com/">Stadia Maps</a> &copy; <a href="https://openmaptiles.org/">OpenMapTiles</a> &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  },
  maptiler: {
    url: "https://api.maptiler.com/maps/dataviz-dark/{z}/{x}/{y}@2x.png?key={key}",
    subdomains: "",
    maxZoom: 20,
    attr: '&copy; <a href="https://www.maptiler.com/copyright/">MapTiler</a> &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  },
};

function pickTileProvider() {
  const want = new URLSearchParams(location.search).get("tiles");
  const chosen = TILE_PROVIDERS[want];
  if (!chosen) return TILE_PROVIDERS.osm;
  if (chosen.url.includes("{key}")) {
    const key = FREE_KEYS[want];
    if (!key) {
      console.warn("[ATCS] no key for tiles=" + want + ", using OpenStreetMap");
      return TILE_PROVIDERS.osm;
    }
    return Object.assign({}, chosen, { url: chosen.url.replace("{key}", key) });
  }
  return chosen;
}

const API_BASE = (
  new URLSearchParams(location.search).get("api") ||
  window.ATCS_API_BASE ||
  ((location.protocol === "http:" || location.protocol === "https:") ? location.origin : "http://localhost:8000")
).replace(/\/$/, "") + "/api/v1";
const POLL_MS = 1500;

const STATUS_ORDER = ["LANCAR", "PADAT", "MACET"];
const STATUS_CLASS = {
  LANCAR: "st-LANCAR", PADAT: "st-PADAT", MACET: "st-MACET",
  OFFLINE: "st-OFFLINE",
};

const NOTES = {
  LANCAR: "Arus lalu lintas lancar, tidak ada penumpukan kendaraan.",
  PADAT: "Volume kendaraan meningkat, pantau pergerakan tiap 5 menit.",
  MACET: "Kepadatan tinggi. Pengaturan simpang perlu dikoordinasikan.",
};

const byId = (id) => document.getElementById(id);

const el = {
  viewMap: byId("view-map"),
  viewCount: byId("view-count"),
  feed: byId("stage-video"),
  backBtn: byId("back-btn"),
  camChip: byId("cam-chip"),
  liveBadge: byId("live-badge"),
  liveBadgeText: byId("live-badge-text"),
  streamOverlay: byId("stream-overlay"),
  connErrorBanner: byId("conn-error-banner"),
  connErrorText: byId("conn-error-text"),
  connRetryBtn: byId("conn-retry-btn"),

  clockTime: byId("clock-time"),
  clockDate: byId("clock-date"),
  themeToggleBtn: byId("theme-toggle-btn"),
  themeToggleLabel: byId("theme-toggle-label"),

  navMapBtn: byId("nav-map-btn"),
  navCountBtn: byId("nav-count-btn"),
  navCrudBtn: byId("nav-crud-btn"),
  railOpenBtn: byId("rail-open-btn"),
  dirReopenBtn: byId("dir-reopen-btn"),
  railOpenCount: byId("rail-open-count"),
  mobileOpenCount: byId("mobile-open-count"),
  railCloseBtn: byId("rail-close-btn"),
  railBackdrop: byId("rail-backdrop"),
  dashboardMenu: byId("dashboard-menu"),
  nodeSearch: byId("node-search"),
  nodeSearchClear: byId("node-search-clear"),
  fitMapBtn: byId("btn-fit-map"),
  camTabs: byId("cam-tabs"),

  mapFilterBar: byId("map-filter-bar"),
  filterCountAll: byId("filter-count-all"),
  filterCountLancar: byId("filter-count-lancar"),
  filterCountCongested: byId("filter-count-congested"),
  filterCountOffline: byId("filter-count-offline"),

  menuCount: byId("menu-count"),
  menuList: byId("menu-list"),
  totalKendaraan: byId("total-kendaraan"),
  totalSimpang: byId("total-simpang"),
  netMotor: byId("net-motor"),
  netMobil: byId("net-mobil"),
  netTruk: byId("net-truk"),
  classSplit: {
    motor: byId("class-split-motor"),
    mobil: byId("class-split-mobil"),
    truk: byId("class-split-truk"),
  },

  panelPlace: byId("panel-place"),
  videoStage: byId("video-stage"),
  streamOfflineState: byId("stream-offline-state"),
  streamReloadBtn: byId("stream-reload-btn"),
  resetCounterBtn: byId("reset-counter-btn"),
  resetCounterLabel: byId("reset-counter-label"),
  toggleRecordBtn: byId("toggle-record-btn"),
  drawZoneBtn: byId("draw-zone-btn"),
  saveZoneBtn: byId("save-zone-btn"),
  fullscreenBtn: byId("fullscreen-btn"),
  fullscreenLabel: byId("fullscreen-label"),
  zoneEditorPanel: byId("zone-editor-panel"),
  zeCanvasHint: byId("ze-canvas-hint"),
  zeAddBtn: byId("ze-add-btn"),
  zeZoneList: byId("ze-zone-list"),
  zeNameInput: byId("ze-name-input"),
  zeDirSelect: byId("ze-dir-select"),
  zeSwatches: byId("ze-swatches"),
  zeUndoBtn: byId("ze-undo-btn"),
  zeRedrawBtn: byId("ze-redraw-btn"),
  controlStatus: byId("control-status"),
  exportCsvBtn: byId("btn-export-csv"),
  sumTotal: byId("sum-total"),

  dirSummaryCard: byId("dir-summary-card"),
  dirSummaryCount: byId("dir-summary-count"),
  dirSummaryList: byId("dir-summary-list"),

  countMotor: byId("count-motor"),
  countMobil: byId("count-mobil"),
  countTruk: byId("count-truk"),
  pctMotor: byId("pct-motor"),
  pctMobil: byId("pct-mobil"),
  pctTruk: byId("pct-truk"),
  nodeSplitMotor: byId("node-split-motor"),
  nodeSplitMobil: byId("node-split-mobil"),
  nodeSplitTruk: byId("node-split-truk"),
  avgHour: byId("avg-hour"),
  avgBasis: byId("avg-basis"),
  peakHour: byId("peak-hour"),

  datePickerBtn: byId("btn-date-picker"),
  datePickerLabel: byId("date-picker-label"),
  calPopover: byId("cal-popover"),
  calPrev: byId("cal-prev"),
  calNext: byId("cal-next"),
  calTodayBtn: byId("cal-today-btn"),
  calMonthLabel: byId("cal-month-label"),
  calGrid: byId("cal-grid"),

  chartSub: byId("chart-sub"),
  chartYMax: byId("chart-y-max"),
  chartYMid: byId("chart-y-mid"),
  chart: byId("chart"),
  chartAxis: byId("chart-axis"),
  slotDirSelect: byId("slot-dir-select"),
  slotHourSelect: byId("slot-hour-select"),
  slotDetailBody: byId("slot-detail-body"),
  slotDetailFoot: byId("slot-detail-foot"),
  gauge: byId("gauge"),
  gaugeFill: byId("gauge-fill"),
  occValue: byId("occ-value"),
  gaugeStatus: byId("gauge-status"),
  occLabel: byId("occ-label"),
  occNote: byId("occ-note"),

  manageNodesBtn: byId("btn-manage-nodes"),
  addNodeQuickBtn: byId("btn-add-node-quick"),
  mapPickBanner: byId("map-pick-banner"),
  pickCoordReadout: byId("pick-coord-readout"),
  pickConfirmBtn: byId("pick-confirm-btn"),
  pickCancelBtn: byId("pick-cancel-btn"),

  hoverPopup: byId("marker-hover-popup"),
  hoverNodeName: byId("hover-node-name"),
  hoverStreamBadge: byId("hover-stream-badge"),
  hoverVideoWrap: byId("hover-video-wrap"),
  hoverVideoEmpty: byId("hover-video-empty"),
  hoverMotor: byId("hover-motor"),
  hoverMobil: byId("hover-mobil"),
  hoverTruk: byId("hover-truk"),

  crudModal: byId("node-crud-modal"),
  crudCloseBtn: byId("crud-close-btn"),
  crudNewBtn: byId("crud-new-btn"),
  crudNodeList: byId("crud-node-list"),
  crudForm: byId("crud-node-form"),
  crudFormTitle: byId("crud-form-title"),
  crudModePill: byId("crud-mode-pill"),
  crudNama: byId("crud-nama"),
  crudId: byId("crud-id"),
  crudSource: byId("crud-source"),
  crudSourceHint: byId("crud-source-hint"),
  crudLat: byId("crud-lat"),
  crudLng: byId("crud-lng"),
  crudPickMapBtn: byId("crud-pick-map-btn"),
  crudTruckArea: byId("crud-truck-area"),
  crudHeightRatio: byId("crud-height-ratio"),
  crudScaleFar: byId("crud-scale-far"),
  crudScaleNear: byId("crud-scale-near"),
  crudDirections: byId("crud-directions"),
  crudStatus: byId("crud-status"),
  crudCancelBtn: byId("crud-cancel-btn"),
  crudSubmitBtn: byId("crud-submit-btn"),
};

const nodes = new Map();
const markers = new Map();
let map = null;
let selectedId = null;
let mapFilter = "ALL";
let searchQuery = "";
let resetConfirmTimer = null;
let lastEscapeAt = 0;
let initialLoaded = false;
let backendError = null;

let hoverDebounceTimer = null;
let hoverNodeId = null;
let hoverImgEl = null;

let crudEditingId = null;
let crudTriggerEl = null;
const pickMode = {
  active: false,
  lat: null,
  lng: null,
  prevLat: "",
  prevLng: "",
  marker: null,
};

let todayWibDate = new Date().toLocaleDateString("sv-SE", { timeZone: "Asia/Jakarta" });
let selectedDate = null;
let selectedHour = null;
let selectedDirection = "";
let slotDirOptionsKey = "";
let historyDates = new Set();
const historicalNodes = new Map();
let calViewYear = Number(todayWibDate.slice(0, 4)) || new Date().getFullYear();
let calViewMonth = (Number(todayWibDate.slice(5, 7)) || 1) - 1;
let lastDatesFetchAt = 0;

const total = (node) => node.motor + node.mobil + node.truk;
const fmtNum = (n) => Number(n || 0).toLocaleString("id-ID");

const STREAM_BADGE = {
  LIVE: { text: "COMMAND CENTER - LIVE", cls: "" },
  RECONNECTING: { text: "STREAM RECONNECTING...", cls: "status-reconnecting" },
  OFFLINE: { text: "STREAM OFFLINE", cls: "status-offline" },
  ERROR: { text: "BACKEND OFFLINE", cls: "status-offline" },
};

function streamStatusOf(node) {
  if (!node) return "OFFLINE";
  if (node.streamStatus) return node.streamStatus;
  return node.online ? "LIVE" : "OFFLINE";
}

function activeStreamStatus() {
  if (backendError) return "ERROR";
  if (selectedId && nodes.has(selectedId)) {
    return streamStatusOf(nodes.get(selectedId));
  }
  const list = [...nodes.values()];
  if (list.some((n) => streamStatusOf(n) === "RECONNECTING")) return "RECONNECTING";
  if (list.some((n) => streamStatusOf(n) === "LIVE")) return "LIVE";
  return "OFFLINE";
}

function renderConnectionState() {
  if (!el.connErrorBanner) return;
  el.connErrorBanner.hidden = !backendError;
  if (backendError && el.connErrorText) {
    el.connErrorText.textContent = "Koneksi backend terputus: " + backendError;
  }
}

function renderStreamHealth() {
  const status = activeStreamStatus();
  const meta = STREAM_BADGE[status] || STREAM_BADGE.OFFLINE;
  el.liveBadge.className = "live-badge" + (meta.cls ? " " + meta.cls : "");
  el.liveBadgeText.textContent = meta.text;
  if (el.streamOverlay) el.streamOverlay.hidden = status !== "RECONNECTING";
  if (el.streamOfflineState) {
    const showOffline = Boolean(selectedId && status === "OFFLINE" && !zoneDraw.active);
    el.streamOfflineState.hidden = !showOffline;
  }
}

function rawStatus(node) {
  if (!node.online) return "OFFLINE";
  return STATUS_ORDER.includes(node.status) ? node.status : "unknown";
}
function stClass(node) {
  return STATUS_CLASS[rawStatus(node)] || "st-unknown";
}

function matchesMapFilter(node) {
  const q = searchQuery.trim().toLowerCase();
  if (q) {
    const hay = ((node.nama || "") + " " + (node.id || "")).toLowerCase();
    if (!hay.includes(q)) return false;
  }
  if (mapFilter === "ALL") return true;
  const st = rawStatus(node);
  if (mapFilter === "LANCAR") return st === "LANCAR";
  if (mapFilter === "CONGESTED") return st === "PADAT" || st === "MACET";
  if (mapFilter === "OFFLINE") return st === "OFFLINE";
  return true;
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;",
    '"': "&quot;", "'": "&#39;",
  })[c]);
}

function initMap() {
  const prov = pickTileProvider();
  map = L.map("map", { center: MAP_CENTER, zoom: MAP_ZOOM });
  const tileOpts = {
    maxZoom: prov.maxZoom,
    detectRetina: true,
    attribution: prov.attr,
  };
  if (prov.subdomains) tileOpts.subdomains = prov.subdomains;
  L.tileLayer(prov.url, tileOpts).addTo(map);
  map.on("movestart zoomstart dragstart", () => hideHoverPreview());
}

function markerIcon(node, isFilteredOut) {
  const cls = [
    "veh-marker",
    stClass(node),
    isFilteredOut ? "is-filtered-out" : "",
  ].filter(Boolean).join(" ");
  return L.divIcon({
    className: cls,
    html:
      '<div class="core"></div>' +
      '<div class="pin-label">' + escapeHtml(node.nama) + "</div>",
    iconSize: [44, 44],
    iconAnchor: [22, 22],
  });
}

function positionHoverPopup(node) {
  if (!map || !el.hoverPopup || !el.viewMap || node.lat == null || node.lng == null) return;
  const pt = map.latLngToContainerPoint([node.lat, node.lng]);
  const vw = el.viewMap.clientWidth || 1280;
  const vh = el.viewMap.clientHeight || 720;
  const pw = 288;
  const ph = 265;
  let left = pt.x + 22;
  if (left + pw > vw - 14) left = pt.x - pw - 22;
  left = Math.max(12, Math.min(vw - pw - 12, left));
  let top = pt.y - Math.round(ph * 0.45);
  top = Math.max(64, Math.min(vh - ph - 14, top));
  el.hoverPopup.style.left = Math.round(left) + "px";
  el.hoverPopup.style.top = Math.round(top) + "px";
}

function updateHoverPreviewMeta(node) {
  if (!el.hoverPopup || !node) return;
  const st = streamStatusOf(node);
  const badgeCls = st === "LIVE"
    ? "st-LANCAR"
    : (st === "RECONNECTING" ? "st-PADAT" : "st-OFFLINE");
  el.hoverNodeName.textContent = node.nama || node.id;
  el.hoverStreamBadge.textContent = st;
  el.hoverStreamBadge.className = "status-pill " + badgeCls;
  el.hoverMotor.textContent = fmtNum(node.motor);
  el.hoverMobil.textContent = fmtNum(node.mobil);
  el.hoverTruk.textContent = fmtNum(node.truk);
}

function showHoverPreview(nodeId) {
  if (pickMode.active || !el.hoverPopup || !el.hoverVideoWrap) return;
  const node = nodes.get(nodeId);
  if (!node) return;
  if (hoverNodeId === nodeId && hoverImgEl) {
    updateHoverPreviewMeta(node);
    positionHoverPopup(node);
    return;
  }
  hideHoverPreview();
  hoverNodeId = nodeId;
  updateHoverPreviewMeta(node);
  positionHoverPopup(node);

  if (el.hoverVideoEmpty) {
    el.hoverVideoEmpty.textContent = "Memuat pratinjau...";
    el.hoverVideoEmpty.hidden = false;
  }
  const img = document.createElement("img");
  img.className = "hover-video-img";
  img.alt = "Pratinjau langsung " + (node.nama || nodeId);
  img.decoding = "async";
  img.onload = () => {
    if (el.hoverVideoEmpty) el.hoverVideoEmpty.hidden = true;
  };
  img.onerror = () => {
    if (el.hoverVideoEmpty) {
      el.hoverVideoEmpty.textContent = "Aliran pratinjau tidak tersedia";
      el.hoverVideoEmpty.hidden = false;
    }
  };
  img.src = API_BASE + "/video-feed/" + encodeURIComponent(nodeId) +
    "?preview=1&t=" + Date.now();
  el.hoverVideoWrap.appendChild(img);
  hoverImgEl = img;
  el.hoverPopup.hidden = false;
  el.hoverPopup.setAttribute("aria-hidden", "false");
}

function hideHoverPreview() {
  if (hoverDebounceTimer) {
    clearTimeout(hoverDebounceTimer);
    hoverDebounceTimer = null;
  }
  hoverNodeId = null;
  if (hoverImgEl) {
    hoverImgEl.onload = null;
    hoverImgEl.onerror = null;
    hoverImgEl.src = "";
    hoverImgEl.remove();
    hoverImgEl = null;
  }
  if (el.hoverPopup) {
    el.hoverPopup.hidden = true;
    el.hoverPopup.setAttribute("aria-hidden", "true");
  }
  if (el.hoverVideoEmpty) {
    el.hoverVideoEmpty.textContent = "Memuat pratinjau...";
    el.hoverVideoEmpty.hidden = false;
  }
}

function upsertMarkers() {
  if (!map) return;

  nodes.forEach((node) => {
    if (node.lat == null || node.lng == null) return;

    const status = stClass(node);
    const isOut = !matchesMapFilter(node);
    const iconKey = status + "|" + (isOut ? "1" : "0") + "|" + (node.nama || "");
    const existing = markers.get(node.id);

    if (!existing) {
      const marker = L.marker([node.lat, node.lng], {
        icon: markerIcon(node, isOut),
        riseOnHover: true,
        keyboard: true,
        title: node.nama,
        alt: node.nama,
      });

      marker.on("mouseover", () => {
        if (pickMode.active) return;
        if (hoverDebounceTimer) clearTimeout(hoverDebounceTimer);
        hoverDebounceTimer = setTimeout(() => {
          hoverDebounceTimer = null;
          showHoverPreview(node.id);
        }, 180);
      });
      marker.on("mouseout", () => {
        if (hoverDebounceTimer) {
          clearTimeout(hoverDebounceTimer);
          hoverDebounceTimer = null;
        }
        if (hoverNodeId === node.id) hideHoverPreview();
      });
      marker.on("click", (ev) => {
        L.DomEvent.stopPropagation(ev);
        if (pickMode.active) return;
        hideHoverPreview();
        openCounting(node.id);
      });
      marker.on("dblclick", () => {
        if (pickMode.active) return;
        hideHoverPreview();
        openCounting(node.id);
      });

      marker.addTo(map);
      marker._iconKey = iconKey;
      markers.set(node.id, marker);
      return;
    }

    existing.setLatLng([node.lat, node.lng]);
    if (existing._iconKey !== iconKey) {
      existing.setIcon(markerIcon(node, isOut));
      existing._iconKey = iconKey;
    }
  });
}

function setMapFilter(nextFilter) {
  mapFilter = nextFilter || "ALL";
  if (!el.mapFilterBar) return;
  el.mapFilterBar.querySelectorAll(".filter-chip").forEach((chip) => {
    const active = chip.dataset.filter === mapFilter;
    chip.classList.toggle("is-active", active);
    chip.setAttribute("aria-pressed", active ? "true" : "false");
  });
}

if (el.mapFilterBar) {
  el.mapFilterBar.addEventListener("click", (event) => {
    const btn = event.target.closest(".filter-chip");
    if (!btn || !btn.dataset.filter) return;
    setMapFilter(btn.dataset.filter);
    upsertMarkers();
    renderMenu();
  });
}

function renderCamTabs() {
  if (!el.camTabs) return;
  const list = [...nodes.values()];
  el.camTabs.innerHTML = list.map((node, idx) => {
    const st = rawStatus(node);
    const active = node.id === selectedId;
    const vol = total(node);
    const chCode = "CH-" + String(idx + 1).padStart(2, "0");
    return (
      '<button type="button" role="tab" class="cam-tab' + (active ? " is-active" : "") + '"' +
      ' data-id="' + escapeHtml(node.id) + '" data-status="' + st + '"' +
      ' aria-selected="' + (active ? "true" : "false") + '">' +
        '<span class="cam-tab-dot" aria-hidden="true"></span>' +
        '<span>' + chCode + " " + escapeHtml(node.nama || node.id) + "</span>" +
        '<span class="cam-tab-count">' + fmtNum(vol) + "</span>" +
      "</button>"
    );
  }).join("");
}

if (el.camTabs) {
  el.camTabs.addEventListener("click", (event) => {
    const tab = event.target.closest(".cam-tab");
    if (!tab || !tab.dataset.id) return;
    if (tab.dataset.id !== selectedId) {
      openCounting(tab.dataset.id);
    }
  });
}

function renderMenu() {
  const list = [...nodes.values()];
  const grand = list.reduce((sum, node) => sum + total(node), 0);
  const sumMotor = list.reduce((sum, node) => sum + (Number(node.motor) || 0), 0);
  const sumMobil = list.reduce((sum, node) => sum + (Number(node.mobil) || 0), 0);
  const sumTruk = list.reduce((sum, node) => sum + (Number(node.truk) || 0), 0);
  const onlineCnt = list.filter((n) => n.online).length;

  el.totalKendaraan.textContent = fmtNum(grand);
  el.totalSimpang.textContent = onlineCnt + " / " + list.length;
  el.menuCount.textContent = list.length + " titik";
  if (el.railOpenCount) el.railOpenCount.textContent = list.length;
  if (el.mobileOpenCount) el.mobileOpenCount.textContent = list.length;
  if (el.netMotor) el.netMotor.textContent = fmtNum(sumMotor);
  if (el.netMobil) el.netMobil.textContent = fmtNum(sumMobil);
  if (el.netTruk) el.netTruk.textContent = fmtNum(sumTruk);

  const lancarCnt = list.filter((n) => rawStatus(n) === "LANCAR").length;
  const congestedCnt = list.filter((n) => {
    const st = rawStatus(n);
    return st === "PADAT" || st === "MACET";
  }).length;
  const offlineCnt = list.filter((n) => rawStatus(n) === "OFFLINE").length;
  if (el.filterCountAll) el.filterCountAll.textContent = list.length;
  if (el.filterCountLancar) el.filterCountLancar.textContent = lancarCnt;
  if (el.filterCountCongested) el.filterCountCongested.textContent = congestedCnt;
  if (el.filterCountOffline) el.filterCountOffline.textContent = offlineCnt;

  const classMap = { motor: sumMotor, mobil: sumMobil, truk: sumTruk };
  ["motor", "mobil", "truk"].forEach((k) => {
    const seg = el.classSplit[k];
    if (!seg) return;
    seg.dataset.count = classMap[k];
    seg.style.flexGrow = classMap[k] || 0;
  });

  renderCamTabs();

  if (!initialLoaded && !list.length) {
    el.menuList.innerHTML = '<li class="menu-empty">Memuat data simpang...</li>';
    return;
  }
  if (backendError && !list.length) {
    el.menuList.innerHTML =
      '<li class="menu-empty"><div>Koneksi backend terputus.</div>' +
      '<button type="button" class="menu-retry-btn" data-action="retry">Coba Lagi</button></li>';
    return;
  }
  if (!list.length) {
    el.menuList.innerHTML = '<li class="menu-empty">Belum ada simpang terdaftar.</li>';
    return;
  }

  const visible = list.filter(matchesMapFilter);
  if (!visible.length) {
    el.menuList.innerHTML =
      '<li class="menu-empty"><div>Tidak ada simpang sesuai filter atau pencarian.</div>' +
      '<button type="button" class="menu-retry-btn" data-action="reset-filter">Reset Filter</button></li>';
    return;
  }

  el.menuList.innerHTML = visible.map((node) => {
    const st = rawStatus(node);
    const cls = stClass(node);
    const vol = total(node);
    const occ = Math.max(0, Math.min(100, Number(node.occupancy) || 0));
    const m = Number(node.motor) || 0;
    const c = Number(node.mobil) || 0;
    const t = Number(node.truk) || 0;

    return (
      '<li><button type="button" class="menu-item" data-id="' + node.id +
      '" data-status="' + st + '">' +
        '<div class="roster-main">' +
          '<div class="roster-title-row">' +
            '<span class="menu-dot" aria-hidden="true"></span>' +
            '<span class="menu-name">' + escapeHtml(node.nama) + "</span>" +
          "</div>" +
          '<div class="roster-sub">' +
            '<span class="roster-id">' + escapeHtml(node.id) + "</span>" +
            '<span>Mtr ' + fmtNum(m) + " / Mbl " + fmtNum(c) + " / Trk " + fmtNum(t) + "</span>" +
          "</div>" +
        "</div>" +
        '<div class="roster-right">' +
          '<span class="menu-val">' + fmtNum(vol) + "</span>" +
          '<span class="roster-meta-right">' +
            '<span class="menu-occ">' + occ + "%</span>" +
            '<span class="status-pill ' + cls + '">' + st + "</span>" +
          "</span>" +
        "</div>" +
      "</button></li>"
    );
  }).join("");
}

el.menuList.addEventListener("click", (event) => {
  const retryBtn = event.target.closest('[data-action="retry"]');
  if (retryBtn) {
    retryConnection();
    return;
  }
  const resetFilterBtn = event.target.closest('[data-action="reset-filter"]');
  if (resetFilterBtn) {
    searchQuery = "";
    if (el.nodeSearch) el.nodeSearch.value = "";
    if (el.nodeSearchClear) el.nodeSearchClear.hidden = true;
    setMapFilter("ALL");
    upsertMarkers();
    renderMenu();
    return;
  }
  const item = event.target.closest(".menu-item");
  if (item) {
    setMobileRailOpen(false);
    openCounting(item.dataset.id);
  }
});

function showView(which) {
  const toCounting = which === "count";

  el.viewMap.classList.toggle("is-visible", !toCounting);
  el.viewCount.classList.toggle("is-visible", toCounting);

  if (el.navMapBtn) {
    el.navMapBtn.classList.toggle("is-active", !toCounting);
    if (!toCounting) el.navMapBtn.setAttribute("aria-current", "page");
    else el.navMapBtn.removeAttribute("aria-current");
  }
  if (el.navCountBtn) {
    el.navCountBtn.classList.toggle("is-active", toCounting);
    if (toCounting) el.navCountBtn.setAttribute("aria-current", "page");
    else el.navCountBtn.removeAttribute("aria-current");
  }

  if (!toCounting) {
    cancelZoneDraw();
    selectedId = null;
    clearStream();
    renderStreamHealth();
    if (map) map.invalidateSize();
    return;
  }

  hideHoverPreview();
  attachStream(selectedId);
}

function getApiKey() {
  try {
    const qp = new URLSearchParams(window.location.search).get("api_key");
    if (qp && qp.trim()) {
      sessionStorage.setItem("atcs_api_key", qp.trim());
      return qp.trim();
    }
    return (sessionStorage.getItem("atcs_api_key") || "").trim();
  } catch (err) {
    return "";
  }
}

function postHeaders(extra) {
  const headers = Object.assign({}, extra || {});
  const key = getApiKey();
  if (key) headers["X-API-Key"] = key;
  return headers;
}

async function postControlFetch(url, options, allowPrompt) {
  const opts = Object.assign({ method: "POST" }, options || {});
  opts.headers = postHeaders(options && options.headers);
  let res = await fetch(url, opts);
  if (res.status === 401 && allowPrompt && typeof window.prompt === "function") {
    const entered = window.prompt("Masukkan API Key (ATCS_API_KEY) untuk kontrol:");
    if (entered && entered.trim()) {
      try { sessionStorage.setItem("atcs_api_key", entered.trim()); } catch (err) { }
      opts.headers = postHeaders(options && options.headers);
      res = await fetch(url, opts);
    }
  }
  return res;
}

function setFocus(nodeId) {
  const allowPrompt = nodeId !== "none";
  postControlFetch(API_BASE + "/set-focus/" + encodeURIComponent(nodeId), null, allowPrompt)
    .then((res) => {
      if (res.status === 401) {
        el.controlStatus.textContent = "Akses stream ditolak (ATCS_API_KEY tidak valid).";
      }
    })
    .catch(() => { });
}

async function sendControl(action) {
  if (!selectedId) return;

  el.resetCounterBtn.disabled = true;
  el.toggleRecordBtn.disabled = true;
  el.controlStatus.textContent = "Mengirim perintah...";
  try {
    const res = await postControlFetch(
      API_BASE + "/control/" + encodeURIComponent(selectedId) + "/" + action,
      null,
      true
    );
    if (res.status === 401) throw new Error("API Key diperlukan / tidak valid (401)");
    if (!res.ok) throw new Error("HTTP " + res.status);
    el.controlStatus.textContent = action === "reset"
      ? "Perintah reset diterima."
      : "Perintah rekam diterima.";
  } catch (err) {
    el.controlStatus.textContent = "Perintah gagal dikirim: " + err.message;
  } finally {
    el.resetCounterBtn.disabled = false;
    el.toggleRecordBtn.disabled = false;
  }
}

function clearResetArm() {
  if (resetConfirmTimer) {
    clearTimeout(resetConfirmTimer);
    resetConfirmTimer = null;
  }
  if (el.resetCounterBtn) el.resetCounterBtn.classList.remove("is-armed");
  if (el.resetCounterLabel) el.resetCounterLabel.textContent = "Reset Counter";
}

el.resetCounterBtn.addEventListener("click", () => {
  if (!el.resetCounterBtn.classList.contains("is-armed")) {
    el.resetCounterBtn.classList.add("is-armed");
    if (el.resetCounterLabel) el.resetCounterLabel.textContent = "Konfirmasi Reset?";
    el.controlStatus.textContent = "Klik sekali lagi dalam 4 detik untuk mereset counter.";
    resetConfirmTimer = setTimeout(clearResetArm, 4000);
    return;
  }
  clearResetArm();
  sendControl("reset");
});
el.toggleRecordBtn.addEventListener("click", () => sendControl("record"));

if (el.streamReloadBtn) {
  el.streamReloadBtn.addEventListener("click", () => {
    if (!selectedId) return;
    el.feed.src = API_BASE + "/video-feed/" + encodeURIComponent(selectedId) + "?t=" + Date.now();
    setFocus(selectedId);
    el.controlStatus.textContent = "Memuat ulang aliran video...";
  });
}

if (el.fullscreenBtn && el.videoStage) {
  el.fullscreenBtn.addEventListener("click", () => {
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else if (el.videoStage.requestFullscreen) {
      el.videoStage.requestFullscreen().catch(() => {});
    }
  });
  document.addEventListener("fullscreenchange", () => {
    const isFs = Boolean(document.fullscreenElement === el.videoStage);
    el.fullscreenBtn.setAttribute("aria-pressed", isFs ? "true" : "false");
    if (el.fullscreenLabel) {
      el.fullscreenLabel.textContent = isFs ? "Keluar Penuh" : "Layar Penuh";
    }
  });
}

const ZONE_SWATCHES = ["#22c55e", "#38bdf8", "#eab308", "#f97316", "#a855f7", "#f43f5e"];
const DIR_SHORT_LABELS = {
  all: "Semua Arah",
  down: "Bawah",
  up: "Atas",
  left: "Kiri",
  right: "Kanan",
};

const zoneDraw = {
  active: false,
  zones: [],
  activeIndex: 0,
  dragPointIndex: -1,
  suppressNextClick: false,
  raf: null,
};

function zoneCanvas() {
  return document.getElementById("zone-canvas");
}

function hexToRgba(hex, alpha) {
  const clean = String(hex || "").trim().replace("#", "");
  const full = clean.length === 3
    ? clean.split("").map((c) => c + c).join("")
    : clean;
  if (!/^[0-9a-fA-F]{6}$/.test(full)) {
    return "rgba(56, 189, 248, " + alpha + ")";
  }
  const r = parseInt(full.slice(0, 2), 16);
  const g = parseInt(full.slice(2, 4), 16);
  const b = parseInt(full.slice(4, 6), 16);
  return "rgba(" + r + ", " + g + ", " + b + ", " + alpha + ")";
}

function frameDimsForNode(node) {
  const nw = el.feed && (el.feed.naturalWidth || el.feed.videoWidth);
  const nh = el.feed && (el.feed.naturalHeight || el.feed.videoHeight);
  let fw = nw > 0 ? nw : 1280;
  let fh = nh > 0 ? nh : 720;
  if ((!nw || !nh) && node && Array.isArray(node.zones)) {
    let maxX = 0;
    let maxY = 0;
    node.zones.forEach((z) => {
      const pts = (z && (z.points || z.polygon)) || [];
      pts.forEach((p) => {
        if (Array.isArray(p) && p.length >= 2) {
          maxX = Math.max(maxX, Number(p[0]) || 0);
          maxY = Math.max(maxY, Number(p[1]) || 0);
        }
      });
    });
    if (maxX > fw) fw = Math.ceil(maxX);
    if (maxY > fh) fh = Math.ceil(maxY);
  }
  return { fw, fh };
}

function nodeZonesToDraft(node) {
  const { fw, fh } = frameDimsForNode(node);
  const rawList = (node && Array.isArray(node.zones)) ? node.zones : [];
  if (!rawList.length) {
    return [{
      id: "zone_1",
      name: "Utama",
      direction: "all",
      color: ZONE_SWATCHES[2],
      points: [],
    }];
  }
  return rawList.map((z, idx) => {
    if (Array.isArray(z)) {
      const pts = z.map((p) => [
        Math.max(0, Math.min(1, Number(p[0]) > 1 ? Number(p[0]) / fw : Number(p[0]))),
        Math.max(0, Math.min(1, Number(p[1]) > 1 ? Number(p[1]) / fh : Number(p[1]))),
      ]);
      return {
        id: "zone_" + (idx + 1),
        name: rawList.length === 1 ? "Utama" : "Zona " + (idx + 1),
        direction: "all",
        color: ZONE_SWATCHES[idx % ZONE_SWATCHES.length],
        points: pts,
      };
    }
    const rawPts = (z && (z.points || z.polygon)) || [];
    const isNorm = rawPts.length > 0 && rawPts.every((p) =>
      Number(p[0]) >= 0 && Number(p[0]) <= 1 && Number(p[1]) >= 0 && Number(p[1]) <= 1
    );
    const pts = rawPts.map((p) => [
      Math.max(0, Math.min(1, isNorm ? Number(p[0]) : (Number(p[0]) / fw))),
      Math.max(0, Math.min(1, isNorm ? Number(p[1]) : (Number(p[1]) / fh))),
    ]);
    return {
      id: (z && z.id) ? String(z.id) : ("zone_" + (idx + 1)),
      name: (z && z.name) ? String(z.name) : (rawList.length === 1 ? "Utama" : "Zona " + (idx + 1)),
      direction: (z && z.direction) ? String(z.direction) : "all",
      color: (z && z.color) ? String(z.color).toLowerCase() : ZONE_SWATCHES[idx % ZONE_SWATCHES.length],
      points: pts,
    };
  });
}

function activeDraftZone() {
  if (!zoneDraw.zones.length) return null;
  if (zoneDraw.activeIndex < 0 || zoneDraw.activeIndex >= zoneDraw.zones.length) {
    zoneDraw.activeIndex = 0;
  }
  return zoneDraw.zones[zoneDraw.activeIndex];
}

function nextDraftZoneId() {
  const used = new Set(zoneDraw.zones.map((z) => z.id));
  let idx = 1;
  while (used.has("zone_" + idx)) idx += 1;
  return "zone_" + idx;
}

function updateZoneSaveState() {
  const allValid = zoneDraw.zones.length > 0 && zoneDraw.zones.every((z) =>
    String(z.name || "").trim().length > 0 && Array.isArray(z.points) && z.points.length >= 3
  );
  el.saveZoneBtn.disabled = !allValid;
  const az = activeDraftZone();
  if (el.zeUndoBtn) el.zeUndoBtn.disabled = !(az && az.points.length > 0);
  if (el.zeRedrawBtn) el.zeRedrawBtn.disabled = !(az && az.points.length > 0);
  if (el.zeCanvasHint) {
    if (!az) {
      el.zeCanvasHint.textContent = "Tambah zona terlebih dahulu.";
    } else if (az.points.length < 3) {
      el.zeCanvasHint.textContent =
        "Klik kanvas untuk menambah titik (" + az.points.length + "/3 min).";
    } else {
      el.zeCanvasHint.textContent =
        "Klik untuk tambah titik atau seret titik sudut untuk menggeser.";
    }
  }
}

function renderZoneEditorList() {
  if (!el.zeZoneList) return;
  const canDelete = zoneDraw.zones.length > 1;
  el.zeZoneList.innerHTML = zoneDraw.zones.map((z, idx) => {
    const isSel = idx === zoneDraw.activeIndex;
    const dirLbl = DIR_SHORT_LABELS[z.direction] || z.direction || "Semua Arah";
    const ptsCount = Array.isArray(z.points) ? z.points.length : 0;
    const displayName = String(z.name || "").trim() || "(Belum diberi nama)";
    return (
      '<li class="ze-row' + (isSel ? " is-selected" : "") + '" data-idx="' + idx + '">' +
      '<span class="ze-row-dot" style="background:' + escapeHtml(z.color || "#eab308") + '"></span>' +
      '<div class="ze-row-meta">' +
      '<span class="ze-row-name">' + escapeHtml(displayName) + "</span>" +
      '<span class="ze-row-sub">' + escapeHtml(dirLbl) + " / " + ptsCount + " titik</span>" +
      "</div>" +
      '<div class="ze-row-actions">' +
      '<button type="button" class="ze-row-btn" data-action="select" data-idx="' + idx + '">' +
      (isSel ? "Aktif" : "Pilih") +
      "</button>" +
      '<button type="button" class="ze-row-btn is-danger" data-action="delete" data-idx="' + idx + '"' +
      (canDelete ? "" : " disabled") + ">Hapus</button>" +
      "</div>" +
      "</li>"
    );
  }).join("");
}

function syncZoneEditorForm() {
  const az = activeDraftZone();
  if (!az) return;
  if (el.zeNameInput) el.zeNameInput.value = az.name || "";
  if (el.zeDirSelect) el.zeDirSelect.value = az.direction || "all";
  if (el.zeSwatches) {
    const targetColor = String(az.color || "").toLowerCase();
    el.zeSwatches.querySelectorAll(".ze-swatch").forEach((btn) => {
      const match = String(btn.dataset.color || "").toLowerCase() === targetColor;
      btn.classList.toggle("is-selected", match);
      btn.setAttribute("aria-pressed", match ? "true" : "false");
    });
  }
  renderZoneEditorList();
  updateZoneSaveState();
}

function videoBox() {
  const feed = el.feed;
  const stage = feed.parentElement;
  const stageW = stage.clientWidth;
  const stageH = stage.clientHeight;
  const nw = feed.naturalWidth || feed.videoWidth;
  const nh = feed.naturalHeight || feed.videoHeight;
  if (!nw || !nh) return null;
  const scale = Math.min(stageW / nw, stageH / nh);
  const boxW = nw * scale;
  const boxH = nh * scale;
  return { x: (stageW - boxW) / 2, y: (stageH - boxH) / 2, w: boxW, h: boxH };
}

function fitZoneCanvas() {
  const canvas = zoneCanvas();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
}

function drawPolygonBadge(ctx, px, py, text, color, dpr, isActive) {
  if (!text) return;
  ctx.save();
  ctx.font = (isActive ? "600 " : "500 ") + Math.round(11 * dpr) + "px Inter, sans-serif";
  const padX = 7 * dpr;
  const boxH = 20 * dpr;
  const tw = ctx.measureText(text).width;
  const bw = tw + padX * 2 + 4 * dpr;
  const bx = Math.max(4 * dpr, px);
  const by = Math.max(4 * dpr, py - boxH - 4 * dpr);
  ctx.fillStyle = isActive ? "rgba(11, 17, 26, 0.92)" : "rgba(11, 17, 26, 0.78)";
  ctx.fillRect(bx, by, bw, boxH);
  ctx.fillStyle = color;
  ctx.fillRect(bx, by, 3.5 * dpr, boxH);
  ctx.fillStyle = isActive ? "#ffffff" : "#e2e8f0";
  ctx.textBaseline = "middle";
  ctx.fillText(text, bx + padX + 2 * dpr, by + boxH / 2);
  ctx.restore();
}

function drawSingleDraftZone(ctx, z, box, dpr, isActive) {
  if (!z || !Array.isArray(z.points) || z.points.length === 0) return;
  const toPx = (p) => [
    (box.x + p[0] * box.w) * dpr,
    (box.y + p[1] * box.h) * dpr,
  ];
  const pts = z.points.map(toPx);
  const color = z.color || "#38bdf8";

  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  if (pts.length >= 3) ctx.closePath();
  if (pts.length >= 3) {
    ctx.fillStyle = hexToRgba(color, isActive ? 0.22 : 0.10);
    ctx.fill();
  }
  ctx.strokeStyle = isActive ? color : hexToRgba(color, 0.75);
  ctx.lineWidth = (isActive ? 2.5 : 1.5) * dpr;
  ctx.stroke();

  if (isActive) {
    for (const [px, py] of pts) {
      ctx.beginPath();
      ctx.arc(px, py, 5.5 * dpr, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.lineWidth = 1.5 * dpr;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    }
  } else {
    for (const [px, py] of pts) {
      ctx.beginPath();
      ctx.arc(px, py, 3 * dpr, 0, Math.PI * 2);
      ctx.fillStyle = hexToRgba(color, 0.75);
      ctx.fill();
    }
  }

  let minX = pts[0][0];
  let minY = pts[0][1];
  pts.forEach(([px, py]) => {
    if (px < minX) minX = px;
    if (py < minY) minY = py;
  });
  drawPolygonBadge(ctx, minX, minY, String(z.name || "").trim(), color, dpr, isActive);
}

function drawZonePreview() {
  const canvas = zoneCanvas();
  if (!canvas) return;
  zoneDraw.raf = null;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!zoneDraw.active || !zoneDraw.zones.length) return;

  const box = videoBox();
  if (!box) return;
  const dpr = window.devicePixelRatio || 1;

  zoneDraw.zones.forEach((z, idx) => {
    if (idx !== zoneDraw.activeIndex) drawSingleDraftZone(ctx, z, box, dpr, false);
  });
  const active = activeDraftZone();
  if (active) drawSingleDraftZone(ctx, active, box, dpr, true);
}

function scheduleZonePreview() {
  if (zoneDraw.raf == null) zoneDraw.raf = requestAnimationFrame(drawZonePreview);
}

function startZoneDraw() {
  if (!selectedId) return;
  const node = nodes.get(selectedId);
  zoneDraw.active = true;
  zoneDraw.zones = nodeZonesToDraft(node);
  zoneDraw.activeIndex = 0;
  zoneDraw.dragPointIndex = -1;
  zoneDraw.suppressNextClick = false;

  if (el.zoneEditorPanel) el.zoneEditorPanel.hidden = false;
  fitZoneCanvas();
  syncZoneEditorForm();
  scheduleZonePreview();
  zoneCanvas().style.cursor = "crosshair";
  el.saveZoneBtn.hidden = false;
  document.getElementById("draw-zone-label").textContent = "Batal Edit";
  el.controlStatus.textContent = "Mode editor zona aktif. Klik kanvas atau ubah daftar zona.";
}

function cancelZoneDraw() {
  zoneDraw.active = false;
  zoneDraw.zones = [];
  zoneDraw.activeIndex = 0;
  zoneDraw.dragPointIndex = -1;
  zoneDraw.suppressNextClick = false;
  if (zoneDraw.raf != null) { cancelAnimationFrame(zoneDraw.raf); zoneDraw.raf = null; }
  if (el.zoneEditorPanel) el.zoneEditorPanel.hidden = true;
  const canvas = zoneCanvas();
  if (canvas) {
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    canvas.style.cursor = "";
  }
  el.saveZoneBtn.hidden = true;
  el.saveZoneBtn.disabled = true;
  document.getElementById("draw-zone-label").textContent = "Edit Zona";
  el.controlStatus.textContent = "";
}

async function saveZone() {
  if (!selectedId || !zoneDraw.zones.length) return;
  const invalid = zoneDraw.zones.find((z) =>
    !String(z.name || "").trim() || !Array.isArray(z.points) || z.points.length < 3
  );
  if (invalid) {
    el.controlStatus.textContent = "Setiap zona harus memiliki nama dan minimal 3 titik.";
    return;
  }
  const node = nodes.get(selectedId);
  const { fw, fh } = frameDimsForNode(node);
  const payloadZones = zoneDraw.zones.map((z) => ({
    id: z.id,
    name: String(z.name).trim(),
    direction: z.direction || "all",
    color: z.color || "#eab308",
    points: z.points.map((p) => [Number(p[0].toFixed(6)), Number(p[1].toFixed(6))]),
  }));

  el.saveZoneBtn.disabled = true;
  el.controlStatus.textContent = "Menyimpan zona...";
  try {
    const res = await postControlFetch(
      API_BASE + "/nodes/" + encodeURIComponent(selectedId) + "/zones",
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          frame_width: fw,
          frame_height: fh,
          zones: payloadZones,
        }),
      },
      true
    );
    if (res.status === 401) throw new Error("API Key diperlukan / tidak valid (401)");
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || ("HTTP " + res.status));
    if (nodes.has(selectedId) && Array.isArray(body.zones)) {
      nodes.get(selectedId).zones = body.zones;
    }
    cancelZoneDraw();
    await loadRegistry().catch(() => { });
    await poll();
    const cur = currentAnalyticsNode();
    if (cur) renderAnalytics(cur);
    el.controlStatus.textContent = "Semua zona (" + payloadZones.length + ") disimpan & aktif.";
  } catch (err) {
    updateZoneSaveState();
    el.controlStatus.textContent = "Zona gagal disimpan: " + err.message;
  }
}

el.drawZoneBtn.addEventListener("click", () => {
  zoneDraw.active ? cancelZoneDraw() : startZoneDraw();
});
el.saveZoneBtn.addEventListener("click", saveZone);

if (el.zeAddBtn) {
  el.zeAddBtn.addEventListener("click", () => {
    if (!zoneDraw.active) return;
    const idx = zoneDraw.zones.length;
    zoneDraw.zones.push({
      id: nextDraftZoneId(),
      name: "Arah " + (idx + 1),
      direction: "all",
      color: ZONE_SWATCHES[idx % ZONE_SWATCHES.length],
      points: [],
    });
    zoneDraw.activeIndex = zoneDraw.zones.length - 1;
    syncZoneEditorForm();
    scheduleZonePreview();
    if (el.zeNameInput) {
      el.zeNameInput.focus();
      el.zeNameInput.select();
    }
  });
}

if (el.zeZoneList) {
  el.zeZoneList.addEventListener("click", (event) => {
    const btn = event.target.closest("button[data-action]");
    if (!btn) return;
    const idx = Number(btn.dataset.idx);
    if (!Number.isInteger(idx) || idx < 0 || idx >= zoneDraw.zones.length) return;
    if (btn.dataset.action === "select") {
      zoneDraw.activeIndex = idx;
      syncZoneEditorForm();
      scheduleZonePreview();
    } else if (btn.dataset.action === "delete") {
      if (zoneDraw.zones.length <= 1) return;
      zoneDraw.zones.splice(idx, 1);
      if (zoneDraw.activeIndex >= zoneDraw.zones.length) {
        zoneDraw.activeIndex = zoneDraw.zones.length - 1;
      }
      syncZoneEditorForm();
      scheduleZonePreview();
    }
  });
}

if (el.zeNameInput) {
  el.zeNameInput.addEventListener("input", () => {
    const az = activeDraftZone();
    if (!az) return;
    az.name = el.zeNameInput.value;
    renderZoneEditorList();
    updateZoneSaveState();
    scheduleZonePreview();
  });
}

if (el.zeDirSelect) {
  el.zeDirSelect.addEventListener("change", () => {
    const az = activeDraftZone();
    if (!az) return;
    az.direction = el.zeDirSelect.value;
    renderZoneEditorList();
  });
}

if (el.zeSwatches) {
  el.zeSwatches.addEventListener("click", (event) => {
    const btn = event.target.closest(".ze-swatch");
    const az = activeDraftZone();
    if (!btn || !az) return;
    az.color = btn.dataset.color || "#eab308";
    syncZoneEditorForm();
    scheduleZonePreview();
  });
}

if (el.zeUndoBtn) {
  el.zeUndoBtn.addEventListener("click", () => {
    const az = activeDraftZone();
    if (!az || !az.points.length) return;
    az.points.pop();
    renderZoneEditorList();
    updateZoneSaveState();
    scheduleZonePreview();
  });
}

if (el.zeRedrawBtn) {
  el.zeRedrawBtn.addEventListener("click", () => {
    const az = activeDraftZone();
    if (!az) return;
    az.points = [];
    renderZoneEditorList();
    updateZoneSaveState();
    scheduleZonePreview();
  });
}

function findZoneVertexNear(az, cx, cy, box) {
  if (!az || !Array.isArray(az.points) || !box) return -1;
  const hitR2 = 14 * 14;
  let bestIdx = -1;
  let bestD2 = hitR2;
  az.points.forEach((p, idx) => {
    const px = box.x + p[0] * box.w;
    const py = box.y + p[1] * box.h;
    const d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
    if (d2 <= bestD2) {
      bestD2 = d2;
      bestIdx = idx;
    }
  });
  return bestIdx;
}

zoneCanvas().addEventListener("pointerdown", (event) => {
  if (!zoneDraw.active) return;
  const box = videoBox();
  const az = activeDraftZone();
  if (!box || !az) return;
  const rect = zoneCanvas().getBoundingClientRect();
  const cx = event.clientX - rect.left;
  const cy = event.clientY - rect.top;
  const hitIdx = findZoneVertexNear(az, cx, cy, box);
  if (hitIdx >= 0) {
    zoneDraw.dragPointIndex = hitIdx;
    zoneDraw.suppressNextClick = true;
    zoneCanvas().style.cursor = "grabbing";
    if (typeof zoneCanvas().setPointerCapture === "function") {
      try { zoneCanvas().setPointerCapture(event.pointerId); } catch (err) { }
    }
  }
});

zoneCanvas().addEventListener("pointermove", (event) => {
  if (!zoneDraw.active) return;
  const box = videoBox();
  const az = activeDraftZone();
  if (!box || !az) return;
  const rect = zoneCanvas().getBoundingClientRect();
  const cx = event.clientX - rect.left;
  const cy = event.clientY - rect.top;
  if (zoneDraw.dragPointIndex >= 0 && zoneDraw.dragPointIndex < az.points.length) {
    const nx = Math.max(0, Math.min(1, (cx - box.x) / box.w));
    const ny = Math.max(0, Math.min(1, (cy - box.y) / box.h));
    az.points[zoneDraw.dragPointIndex] = [nx, ny];
    scheduleZonePreview();
    return;
  }
  const hitIdx = findZoneVertexNear(az, cx, cy, box);
  zoneCanvas().style.cursor = hitIdx >= 0 ? "grab" : "crosshair";
});

function endVertexDrag(event) {
  if (zoneDraw.dragPointIndex < 0) return;
  zoneDraw.dragPointIndex = -1;
  zoneCanvas().style.cursor = "crosshair";
  if (event && typeof zoneCanvas().releasePointerCapture === "function") {
    try { zoneCanvas().releasePointerCapture(event.pointerId); } catch (err) { }
  }
}

zoneCanvas().addEventListener("pointerup", endVertexDrag);
zoneCanvas().addEventListener("pointercancel", endVertexDrag);

zoneCanvas().addEventListener("click", (event) => {
  if (!zoneDraw.active) return;
  if (zoneDraw.suppressNextClick) {
    zoneDraw.suppressNextClick = false;
    return;
  }
  const az = activeDraftZone();
  const box = videoBox();
  if (!az || !box) return;
  const rect = zoneCanvas().getBoundingClientRect();
  const cx = event.clientX - rect.left;
  const cy = event.clientY - rect.top;
  if (cx < box.x || cx > box.x + box.w || cy < box.y || cy > box.y + box.h) return;
  az.points.push([(cx - box.x) / box.w, (cy - box.y) / box.h]);
  renderZoneEditorList();
  updateZoneSaveState();
  scheduleZonePreview();
});

window.addEventListener("resize", () => {
  if (zoneDraw.active) { fitZoneCanvas(); scheduleZonePreview(); }
  if (el.crudModal && !el.crudModal.hidden) {
    const openHelp = el.crudModal.querySelector(".field-help.is-open");
    if (openHelp) positionHelpPopover(openHelp);
  }
});

function attachStream(nodeId) {
  if (!nodeId) return;
  el.feed.src = API_BASE + "/video-feed/" + nodeId;
  setFocus(nodeId);
}

function clearStream() {
  el.feed.removeAttribute("src");
  setFocus("none");
}

function openCounting(id) {
  const node = nodes.get(id);
  if (!node) return;

  clearResetArm();
  selectedId = id;
  selectedDate = null;
  selectedHour = null;
  selectedDirection = "";
  slotDirOptionsKey = "";
  historicalNodes.clear();
  closeCalendar();
  updateDatePickerButton();
  el.controlStatus.textContent = "";
  renderCamTabs();
  renderAnalytics(node);
  loadHistoryDates();

  if (performance.now() - lastEscapeAt < 500) return;
  showView("count");
}

el.backBtn.addEventListener("click", () => {
  closeCalendar();
  selectedDate = null;
  showView("map");
});

el.exportCsvBtn.addEventListener("click", async () => {
  if (!selectedId || !nodes.has(selectedId)) {
    el.controlStatus.textContent = "Pilih simpang terlebih dahulu.";
    return;
  }
  const btn = el.exportCsvBtn;
  const targetDate = selectedDate || todayWibDate;
  btn.disabled = true;
  btn.querySelector("span").textContent = "Mengunduh...";
  try {
    const query = selectedDate ? "?date=" + encodeURIComponent(selectedDate) : "";
    const res = await fetch(
      API_BASE + "/export-csv/" + encodeURIComponent(selectedId) + query
    );
    if (!res.ok) throw new Error("HTTP " + res.status);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const cd = res.headers.get("Content-Disposition") || "";
    const match = /filename="?([^"]+)"?/i.exec(cd);
    if (match && match[1]) {
      a.download = match[1];
    } else {
      const node = nodes.get(selectedId);
      const rawName = (node && node.nama) ? node.nama : selectedId;
      const safeName = String(rawName).trim().replace(/[^A-Za-z0-9]+/g, "_").replace(/^_+|_+$/g, "") || selectedId;
      const dParts = String(targetDate).split("-");
      const ddmmyyyy = dParts.length === 3 ? (dParts[2] + "-" + dParts[1] + "-" + dParts[0]) : targetDate;
      a.download = "laporan_counting_" + safeName + "_" + ddmmyyyy + ".csv";
    }
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    el.controlStatus.textContent = "Laporan CSV berhasil diunduh.";
  } catch (err) {
    el.controlStatus.textContent = "Export CSV gagal: " + err.message;
  } finally {
    btn.disabled = false;
    btn.querySelector("span").textContent = "Export CSV";
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if (pickMode.active) {
    finishPickMode(false);
    return;
  }
  if (el.crudModal && !el.crudModal.hidden) {
    if (dismissActiveFieldHelp()) return;
    closeCrudModal(false);
    return;
  }
  if (!el.calPopover.hidden) {
    closeCalendar();
    return;
  }
  if (zoneDraw.active) {
    cancelZoneDraw();
    return;
  }
  if (document.body.classList.contains("mobile-rail-open")) {
    setMobileRailOpen(false);
    if (el.railOpenBtn) el.railOpenBtn.focus();
    return;
  }
  if (el.viewCount.classList.contains("is-visible")) {
    lastEscapeAt = performance.now();
    showView("map");
    return;
  }
  if (hoverNodeId) hideHoverPreview();
});

window.addEventListener("blur", () => hideHoverPreview());

const MONTH_NAMES_ID = [
  "Januari", "Februari", "Maret", "April", "Mei", "Juni",
  "Juli", "Agustus", "September", "Oktober", "November", "Desember",
];
const MONTH_SHORT_ID = [
  "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
  "Jul", "Agu", "Sep", "Okt", "Nov", "Des",
];

function formatShortDateId(dateStr) {
  if (!dateStr || dateStr.length !== 10) return dateStr || "";
  const y = dateStr.slice(0, 4);
  const m = Number(dateStr.slice(5, 7)) - 1;
  const d = Number(dateStr.slice(8, 10));
  return d + " " + (MONTH_SHORT_ID[m] || "") + " " + y;
}

function updateDatePickerButton() {
  el.datePickerLabel.textContent = selectedDate
    ? formatShortDateId(selectedDate)
    : "Hari Ini";
  el.datePickerBtn.classList.toggle("is-historical", Boolean(selectedDate));
}

function closeCalendar() {
  el.calPopover.hidden = true;
  el.datePickerBtn.setAttribute("aria-expanded", "false");
}

function openCalendar() {
  const ref = selectedDate || todayWibDate;
  calViewYear = Number(ref.slice(0, 4)) || calViewYear;
  calViewMonth = (Number(ref.slice(5, 7)) || 1) - 1;
  renderCalendar();
  el.calPopover.hidden = false;
  el.datePickerBtn.setAttribute("aria-expanded", "true");
}

function renderCalendar() {
  el.calMonthLabel.textContent = MONTH_NAMES_ID[calViewMonth] + " " + calViewYear;
  const firstDow = new Date(Date.UTC(calViewYear, calViewMonth, 1)).getUTCDay();
  const daysInMonth = new Date(Date.UTC(calViewYear, calViewMonth + 1, 0)).getUTCDate();
  const activeDate = selectedDate || todayWibDate;
  const ym = String(calViewYear) + "-" + String(calViewMonth + 1).padStart(2, "0");

  const cells = [];
  for (let i = 0; i < firstDow; i++) {
    cells.push('<span class="cal-pad" aria-hidden="true"></span>');
  }
  for (let d = 1; d <= daysInMonth; d++) {
    const ds = ym + "-" + String(d).padStart(2, "0");
    const hasData = historyDates.has(ds);
    const isSelected = ds === activeDate;
    const isToday = ds === todayWibDate;
    const isFuture = todayWibDate && ds > todayWibDate;
    const cls = ["cal-day"];
    if (hasData) cls.push("has-data");
    if (isToday) cls.push("is-today");
    if (isSelected) cls.push("is-selected");
    if (isFuture) cls.push("is-future");
    cells.push(
      '<button type="button" class="' + cls.join(" ") + '" data-date="' + ds + '"' +
      (isFuture ? " disabled" : "") + ' aria-pressed="' + (isSelected ? "true" : "false") +
      '">' + d + "</button>"
    );
  }
  el.calGrid.innerHTML = cells.join("");
}

async function selectDate(dateStr) {
  const next = !dateStr || dateStr === todayWibDate ? null : dateStr;
  selectedDate = next;
  selectedHour = null;
  selectedDirection = "";
  slotDirOptionsKey = "";
  updateDatePickerButton();
  closeCalendar();

  if (!selectedDate) {
    historicalNodes.clear();
    if (selectedId && nodes.has(selectedId)) renderAnalytics(nodes.get(selectedId));
    return;
  }

  try {
    const res = await fetch(
      API_BASE + "/traffic-data?date=" + encodeURIComponent(selectedDate),
      { cache: "no-store" }
    );
    if (!res.ok) throw new Error("HTTP " + res.status);
    const payload = await res.json();
    historicalNodes.clear();
    Object.entries(payload.nodes || {}).forEach(([id, raw]) => {
      historicalNodes.set(id, mapNodePayload(id, raw, nodes.get(id)));
    });
    if (selectedId) {
      const target = historicalNodes.get(selectedId) || nodes.get(selectedId);
      if (target) renderAnalytics(target);
    }
  } catch (err) {
    el.controlStatus.textContent = "Gagal memuat data tanggal " + selectedDate + ".";
  }
}

async function loadHistoryDates() {
  lastDatesFetchAt = Date.now();
  try {
    const res = await fetch(API_BASE + "/history/dates", { cache: "no-store" });
    if (!res.ok) return;
    const payload = await res.json();
    if (payload.today) todayWibDate = payload.today;
    historyDates = new Set(payload.dates || []);
    if (!el.calPopover.hidden) renderCalendar();
  } catch (err) {
    /* Non-fatal: calendar still navigates dates manually. */
  }
}

el.datePickerBtn.addEventListener("click", (event) => {
  event.stopPropagation();
  el.calPopover.hidden ? openCalendar() : closeCalendar();
});

el.calPopover.addEventListener("click", (event) => event.stopPropagation());

el.calPrev.addEventListener("click", () => {
  calViewMonth -= 1;
  if (calViewMonth < 0) { calViewMonth = 11; calViewYear -= 1; }
  renderCalendar();
});

el.calNext.addEventListener("click", () => {
  calViewMonth += 1;
  if (calViewMonth > 11) { calViewMonth = 0; calViewYear += 1; }
  renderCalendar();
});

el.calTodayBtn.addEventListener("click", () => {
  calViewYear = Number(todayWibDate.slice(0, 4)) || calViewYear;
  calViewMonth = (Number(todayWibDate.slice(5, 7)) || 1) - 1;
  selectDate(todayWibDate);
});

el.calGrid.addEventListener("click", (event) => {
  const btn = event.target.closest(".cal-day");
  if (!btn || btn.disabled) return;
  selectDate(btn.dataset.date);
});

document.addEventListener("click", (event) => {
  if (el.calPopover.hidden) return;
  if (!el.calPopover.contains(event.target) && !el.datePickerBtn.contains(event.target)) {
    closeCalendar();
  }
});

function currentAnalyticsNode() {
  if (!selectedId) return null;
  if (selectedDate && historicalNodes.has(selectedId)) {
    return historicalNodes.get(selectedId);
  }
  return nodes.get(selectedId) || null;
}

function aggregateSlotByDirection(node) {
  const agg = {};
  Object.values(node && node.slotCounts ? node.slotCounts : {}).forEach((sb) => {
    const bd = sb && sb.by_direction;
    if (!bd || typeof bd !== "object") return;
    Object.entries(bd).forEach(([name, counts]) => {
      if (!counts || typeof counts !== "object") return;
      if (!agg[name]) agg[name] = { motor: 0, mobil: 0, truk: 0 };
      agg[name].motor += Number(counts.motor) || 0;
      agg[name].mobil += Number(counts.mobil) || 0;
      agg[name].truk += Number(counts.truk) || 0;
    });
  });
  return agg;
}

function effectiveByDirection(node) {
  const direct = (node && node.byDirection && typeof node.byDirection === "object")
    ? node.byDirection
    : {};
  if (Object.keys(direct).length > 0) return direct;
  return aggregateSlotByDirection(node);
}

function renderDirectionSummary(node, liveNode) {
  if (!el.dirSummaryCard || !el.dirSummaryList) return;
  const zones = (node && Array.isArray(node.zones) && node.zones.length)
    ? node.zones
    : ((liveNode && Array.isArray(liveNode.zones)) ? liveNode.zones : []);
  const byDir = effectiveByDirection(node);

  const colorMap = new Map();
  const orderedNames = [];
  zones.forEach((z, idx) => {
    if (!z || typeof z !== "object") return;
    const name = String(z.name || "").trim();
    if (!name) return;
    if (!colorMap.has(name)) {
      colorMap.set(name, String(z.color || ZONE_SWATCHES[idx % ZONE_SWATCHES.length]));
      orderedNames.push(name);
    }
  });
  Object.keys(byDir).forEach((name) => {
    if (!orderedNames.includes(name)) orderedNames.push(name);
  });

  const entries = orderedNames
    .filter((name) => Boolean(byDir[name]) || zones.length > 1)
    .map((name, idx) => {
      const b = byDir[name] || {};
      const m = Number(b.motor) || 0;
      const c = Number(b.mobil) || 0;
      const t = Number(b.truk) || 0;
      return {
        name,
        color: colorMap.get(name) || ZONE_SWATCHES[idx % ZONE_SWATCHES.length],
        motor: m,
        mobil: c,
        truk: t,
        total: m + c + t,
      };
    });

  const isSingleLegacy = entries.length <= 1 && zones.length <= 1 && (
    entries.length === 0 ||
    ["Utama", "zone", "Zona 1"].includes(entries[0].name)
  );
  if (isSingleLegacy || entries.length === 0) {
    el.dirSummaryCard.hidden = true;
    el.dirSummaryList.innerHTML = "";
    return;
  }

  const sumAll = entries.reduce((acc, item) => acc + item.total, 0);
  el.dirSummaryCard.hidden = false;
  if (el.dirSummaryCount) {
    el.dirSummaryCount.textContent = entries.length + " arah";
  }

  el.dirSummaryList.innerHTML = entries.map((item) => {
    const pct = sumAll > 0 ? Math.round((item.total / sumAll) * 100) : 0;
    const widthPct = sumAll > 0 ? Math.max(item.total > 0 ? 3 : 0, (item.total / sumAll) * 100) : 0;
    return (
      '<div class="dir-row">' +
      '<div class="dir-row-top">' +
      '<span class="dir-row-name">' +
      '<i class="dir-dot" style="background:' + escapeHtml(item.color) + '"></i>' +
      "<span>" + escapeHtml(item.name) + "</span>" +
      "</span>" +
      '<span class="dir-row-total">' + fmtNum(item.total) +
      '<span class="dir-row-pct">(' + pct + "%)</span>" +
      "</span>" +
      "</div>" +
      '<div class="dir-bar-track" aria-hidden="true">' +
      '<div class="dir-bar-fill" style="width:' + widthPct.toFixed(1) + "%;background:" +
      escapeHtml(item.color) + '"></div>' +
      "</div>" +
      '<div class="dir-row-breakdown">' +
      '<span><i class="bd-motor"></i>Motor ' + fmtNum(item.motor) + "</span>" +
      '<span><i class="bd-mobil"></i>Mobil ' + fmtNum(item.mobil) + "</span>" +
      '<span><i class="bd-truk"></i>Truk/Bus ' + fmtNum(item.truk) + "</span>" +
      "</div>" +
      "</div>"
    );
  }).join("");
}

function renderAnalytics(node) {
  const liveNode = nodes.get(node.id) || node;
  const cls = stClass(selectedDate ? liveNode : node);

  el.panelPlace.textContent = node.nama;
  el.camChip.textContent = "CAM " +
    String([...nodes.keys()].indexOf(node.id) + 1).padStart(2, "0");
  el.camChip.className = "cam-chip " + cls;

  renderStreamHealth();

  const tot = total(node);
  el.sumTotal.textContent = fmtNum(tot);

  const mVal = Number(node.motor) || 0;
  const cVal = Number(node.mobil) || 0;
  const tVal = Number(node.truk) || 0;

  el.countMotor.textContent = fmtNum(mVal);
  el.countMobil.textContent = fmtNum(cVal);
  el.countTruk.textContent = fmtNum(tVal);

  if (el.pctMotor) el.pctMotor.textContent = (tot > 0 ? Math.round((mVal / tot) * 100) : 0) + "%";
  if (el.pctMobil) el.pctMobil.textContent = (tot > 0 ? Math.round((cVal / tot) * 100) : 0) + "%";
  if (el.pctTruk) el.pctTruk.textContent = (tot > 0 ? Math.round((tVal / tot) * 100) : 0) + "%";

  if (el.nodeSplitMotor) {
    el.nodeSplitMotor.dataset.count = mVal;
    el.nodeSplitMotor.style.flexGrow = mVal || 0;
  }
  if (el.nodeSplitMobil) {
    el.nodeSplitMobil.dataset.count = cVal;
    el.nodeSplitMobil.style.flexGrow = cVal || 0;
  }
  if (el.nodeSplitTruk) {
    el.nodeSplitTruk.dataset.count = tVal;
    el.nodeSplitTruk.style.flexGrow = tVal || 0;
  }
  renderCamTabs();

  el.avgHour.textContent = fmtNum(averagePerHour(node));
  el.avgBasis.textContent = node.avgBasisLabel ||
    (selectedDate ? "rata-rata 24 jam" : "menunggu data sesi...");
  el.peakHour.textContent = selectedDate
    ? "-"
    : (node.startTime ? node.peakOccupancy : 0);

  el.chartSub.textContent = selectedDate
    ? "24 jam - " + formatShortDateId(selectedDate) + " (WIB)"
    : "24 jam (00:00 - 23:00 WIB)";

  renderDirectionSummary(node, liveNode);
  renderChart(node);
  renderGauge(liveNode);
}

function averagePerHour(node) {
  if (node.avgPerHour != null) return node.avgPerHour;
  if (selectedDate) return Math.round(total(node) / 24);
  const elapsed = node.startTime ? Math.max((Date.now() / 1000 - node.startTime) / 3600, 0) : 0;
  const slots = node.slotCounts || {};
  const activeSlots = Object.values(slots).filter((b) => (Number(b && b.total) || 0) > 0).length;
  const activeHours = Math.max(elapsed, activeSlots * 0.25, 0.25);
  return total(node) > 0 ? Math.round(total(node) / activeHours) : 0;
}

function chartData(node) {
  const raw = node.hourlyCounts || {};
  const cm = Number(node.motor) || 0;
  const cb = Number(node.mobil) || 0;
  const ct = Number(node.truk) || 0;
  const csum = cm + cb + ct;

  const hours = Array.from({ length: 24 }, (_, h) => String(h).padStart(2, "0"));
  return hours.map((hour) => {
    const b = raw[hour];
    let motor = 0;
    let mobil = 0;
    let truk = 0;
    let tot = 0;

    if (b != null && typeof b === "object") {
      motor = Number(b.motor) || 0;
      mobil = Number(b.mobil) || 0;
      truk = Number(b.truk) || 0;
      tot = Number(b.total) || motor + mobil + truk;
    } else {
      tot = Number(b || 0);
    }

    const sum = motor + mobil + truk;
    if (tot > sum) {
      const gap = tot - sum;
      if (csum > 0) {
        const gm = Math.floor((gap * cm) / csum);
        const gb = Math.floor((gap * cb) / csum);
        motor += gm;
        mobil += gb;
        truk += Math.max(0, gap - gm - gb);
      } else {
        motor += gap;
      }
    }
    return { hour, motor, mobil, truk, total: tot };
  });
}

const CLASS_META = [
  { key: "motor", label: "Motor" },
  { key: "mobil", label: "Mobil" },
  { key: "truk", label: "Truk/Bus" },
];

const SEG_ORDER = ["motor", "mobil", "truk"];

let chartKey = "";

function chartBarHtml(p) {
  const segs = SEG_ORDER.map((k) =>
    '<i class="seg seg-' + k + '" data-cls="' + k + '"></i>').join("");
  const rows = CLASS_META.map((m) =>
    '<span class="tip-row"><i class="dot-' + m.key + '"></i>' + m.label +
    '<b data-v="' + m.key + '">0</b></span>').join("");
  return (
    '<button type="button" class="chart-bar" data-hour="' + p.hour + '">' +
    '<div class="chart-stack">' + segs + "</div>" +
    '<div class="chart-tip" role="tooltip">' +
    '<div class="tip-head"><span class="tip-name"></span>' +
    '<span class="tip-total"></span></div>' +
    '<div class="tip-breakdown">' + rows + "</div>" +
    "</div>" +
    "</button>"
  );
}

function paintChart(points, peak) {
  if (el.chartYMax) el.chartYMax.textContent = fmtNum(peak);
  if (el.chartYMid) el.chartYMid.textContent = fmtNum(Math.round(peak / 2));
  const bars = el.chart.querySelectorAll(".chart-bar");
  const pct = (v) => (peak > 0 ? (v / peak) * 100 : 0);

  points.forEach((p, i) => {
    const bar = bars[i];
    if (!bar) return;

    let topKey = null;
    SEG_ORDER.forEach((k) => { if (p[k] > 0) topKey = k; });

    SEG_ORDER.forEach((k) => {
      const seg = bar.querySelector('[data-cls="' + k + '"]');
      if (!seg) return;
      seg.style.height = pct(p[k]) + "%";
      seg.classList.toggle("is-top", k === topKey);
    });

    bar.classList.toggle("is-peak", peak > 0 && p.total === peak);
    bar.classList.toggle("is-selected", p.hour === selectedHour);
    bar.classList.toggle("tip-left", i < 5);
    bar.classList.toggle("tip-right", i > 18);
    bar.setAttribute("aria-pressed", p.hour === selectedHour ? "true" : "false");
    bar.querySelector(".tip-name").textContent = p.hour + ":00 WIB";
    bar.querySelector(".tip-total").textContent = fmtNum(p.total) + " Kendaraan";
    CLASS_META.forEach((m) => {
      bar.querySelector('[data-v="' + m.key + '"]').textContent = fmtNum(p[m.key]);
    });
    bar.setAttribute("aria-label",
      p.hour + ":00, total " + fmtNum(p.total) + " kendaraan");
  });
}

function formatSlotInterval(slotKey, sessionStarts) {
  const [hh, mm] = slotKey.split(":").map(Number);
  const startMin = hh * 60 + mm;
  const endMin = startMin + 15;
  const endStr =
    String(Math.floor(endMin / 60) % 24).padStart(2, "0") +
    ":" +
    String(endMin % 60).padStart(2, "0");

  let matched = null;
  (sessionStarts || []).forEach((raw) => {
    const parts = String(raw || "").trim().split(":");
    if (parts.length !== 2) return;
    const sh = Number(parts[0]);
    const sm = Number(parts[1]);
    if (!Number.isFinite(sh) || !Number.isFinite(sm)) return;
    const sMin = sh * 60 + sm;
    if (sMin >= startMin && sMin < endMin && (!matched || sMin < matched.min)) {
      matched = {
        min: sMin,
        label: String(sh).padStart(2, "0") + ":" + String(sm).padStart(2, "0"),
      };
    }
  });
  return matched
    ? matched.label + " (system start) - " + endStr
    : slotKey + " - " + endStr;
}

function defaultDrilldownHour(points, node) {
  for (let i = points.length - 1; i >= 0; i--) {
    if (points[i].total > 0) return points[i].hour;
  }
  const slotHours = Object.keys(node.slotCounts || {}).map((k) => k.slice(0, 2)).sort();
  if (slotHours.length) return slotHours[slotHours.length - 1];
  const starts = (node.sessionStarts || []).map((s) => s.slice(0, 2)).sort();
  if (starts.length) return starts[starts.length - 1];
  if (!selectedDate) {
    return new Date().toLocaleTimeString("en-GB", {
      timeZone: "Asia/Jakarta",
      hour: "2-digit",
    }).slice(0, 2);
  }
  return "00";
}

function availableSlotDirections(node) {
  const dirs = [];
  const addDir = (name) => {
    const clean = String(name || "").trim();
    if (clean && !dirs.includes(clean)) dirs.push(clean);
  };
  const zones = (node && Array.isArray(node.zones)) ? node.zones : [];
  if (zones.length > 1) {
    zones.forEach((z) => {
      if (z && typeof z === "object") addDir(z.name);
    });
  }
  Object.keys((node && node.byDirection) || {}).forEach(addDir);
  Object.values((node && node.slotCounts) || {}).forEach((sb) => {
    if (sb && sb.by_direction && typeof sb.by_direction === "object") {
      Object.keys(sb.by_direction).forEach(addDir);
    }
  });
  return dirs;
}

function syncSlotDirectionSelect(node) {
  if (!el.slotDirSelect) return;
  const dirs = availableSlotDirections(node);
  if (selectedDirection && !dirs.includes(selectedDirection)) {
    selectedDirection = "";
  }
  const nextKey = dirs.join("\u0001");
  if (nextKey !== slotDirOptionsKey) {
    slotDirOptionsKey = nextKey;
    el.slotDirSelect.innerHTML =
      '<option value="">Semua Arah</option>' +
      dirs.map((d) => '<option value="' + escapeHtml(d) + '">' + escapeHtml(d) + "</option>").join("");
  }
  el.slotDirSelect.value = selectedDirection;
  el.slotDirSelect.disabled = dirs.length === 0;
}

function renderSlotDetail(node, points) {
  if (!selectedHour || !/^\d{2}$/.test(selectedHour)) {
    selectedHour = defaultDrilldownHour(points, node);
  }
  syncSlotDirectionSelect(node);

  el.slotHourSelect.innerHTML = points.map((p) => {
    const suffix = p.total > 0 ? " (" + fmtNum(p.total) + ")" : "";
    return '<option value="' + p.hour + '"' +
      (p.hour === selectedHour ? " selected" : "") + ">" +
      p.hour + ":00 - " + p.hour + ":59" + suffix + "</option>";
  }).join("");
  el.slotHourSelect.value = selectedHour;

  const slots = node.slotCounts || {};
  const starts = node.sessionStarts || [];
  let sumM = 0;
  let sumC = 0;
  let sumT = 0;
  let sumTot = 0;

  const rows = [0, 15, 30, 45].map((m) => {
    const skey = selectedHour + ":" + String(m).padStart(2, "0");
    const b = slots[skey] || {};
    let motor = 0;
    let mobil = 0;
    let truk = 0;
    let tot = 0;
    if (selectedDirection) {
      const db = (b.by_direction && b.by_direction[selectedDirection]) || {};
      motor = Number(db.motor) || 0;
      mobil = Number(db.mobil) || 0;
      truk = Number(db.truk) || 0;
      tot = motor + mobil + truk;
    } else {
      motor = Number(b.motor) || 0;
      mobil = Number(b.mobil) || 0;
      truk = Number(b.truk) || 0;
      tot = Math.max(Number(b.total) || 0, motor + mobil + truk);
    }
    sumM += motor;
    sumC += mobil;
    sumT += truk;
    sumTot += tot;

    const label = formatSlotInterval(skey, starts);
    const hasStart = label.includes("(system start)");
    const cls = [tot > 0 ? "is-active" : "", hasStart ? "is-start" : ""]
      .filter(Boolean).join(" ");
    return (
      '<tr class="' + cls + '">' +
      "<td>" + label + "</td>" +
      "<td>" + fmtNum(motor) + "</td>" +
      "<td>" + fmtNum(mobil) + "</td>" +
      "<td>" + fmtNum(truk) + "</td>" +
      "<td><b>" + fmtNum(tot) + "</b></td>" +
      "</tr>"
    );
  });
  el.slotDetailBody.innerHTML = rows.join("");

  if (el.slotDetailFoot) {
    const footLabel = selectedDirection
      ? "Total Jam " + selectedHour + ":00 (" + escapeHtml(selectedDirection) + ")"
      : "Total Jam " + selectedHour + ":00";
    el.slotDetailFoot.innerHTML =
      "<tr>" +
      "<td>" + footLabel + "</td>" +
      '<td class="ft-motor">' + fmtNum(sumM) + "</td>" +
      '<td class="ft-mobil">' + fmtNum(sumC) + "</td>" +
      '<td class="ft-truk">' + fmtNum(sumT) + "</td>" +
      '<td class="ft-total">' + fmtNum(sumTot) + "</td>" +
      "</tr>";
  }
}

function selectChartHour(hour) {
  if (!hour || hour === selectedHour) return;
  selectedHour = hour;
  const node = currentAnalyticsNode();
  if (node) renderChart(node);
}

el.chart.addEventListener("click", (event) => {
  const bar = event.target.closest(".chart-bar");
  if (bar && bar.dataset.hour) selectChartHour(bar.dataset.hour);
});

el.slotHourSelect.addEventListener("change", () => {
  selectChartHour(el.slotHourSelect.value);
});

if (el.slotDirSelect) {
  el.slotDirSelect.addEventListener("change", () => {
    selectedDirection = el.slotDirSelect.value || "";
    const node = currentAnalyticsNode();
    if (node) renderChart(node);
  });
}

function renderChart(node) {
  const points = chartData(node);
  const peak = points.length ? Math.max(...points.map((p) => p.total)) : 0;
  const key = points.map((p) => p.hour).join(",");

  if (key !== chartKey) {
    chartKey = key;
    el.chart.innerHTML = points.map(chartBarHtml).join("");
    el.chartAxis.innerHTML = points.map((p, i) => {
      const showTick = (i % 3 === 0) || i === 23;
      return "<span>" + (showTick ? p.hour : "") + "</span>";
    }).join("");
  }

  renderSlotDetail(node, points);
  paintChart(points, peak);

  el.chart.setAttribute(
    "aria-label",
    "Diagram batang bertumpuk jumlah kendaraan 24 jam: motor, mobil, truk/bus. " +
    "Puncak " + peak + " kendaraan."
  );
}

function renderGauge(node) {
  const cls = stClass(node);
  const pct = Math.max(0, Math.min(100, node.occupancy));

  el.gauge.className = "gauge " + cls;
  el.gaugeFill.style.width = pct + "%";
  el.occValue.textContent = pct + "%";

  el.gaugeStatus.className = "gauge-status occ-badge " + cls;
  el.occLabel.textContent = rawStatus(node);
  el.occNote.textContent = NOTES[node.status] || "";
}

function pruneRemovedNodes(validIds) {
  const removed = [];
  nodes.forEach((_v, id) => {
    if (!validIds.has(id)) removed.push(id);
  });
  removed.forEach((id) => {
    nodes.delete(id);
    const m = markers.get(id);
    if (m) {
      if (map) m.removeFrom(map);
      markers.delete(id);
    }
    if (hoverNodeId === id) hideHoverPreview();
    if (selectedId === id && el.viewCount.classList.contains("is-visible")) {
      showView("map");
    }
  });
}

async function loadRegistry() {
  const res = await fetch(API_BASE + "/nodes", { cache: "no-store" });
  if (!res.ok) throw new Error("HTTP " + res.status);
  const payload = await res.json();
  const validIds = new Set();
  (payload.nodes || []).forEach((incoming) => {
    validIds.add(incoming.id);
    const prev = nodes.get(incoming.id);
    nodes.set(incoming.id, {
      id: incoming.id,
      nama: incoming.nama || (prev && prev.nama) || incoming.id,
      lat: incoming.lat != null ? incoming.lat : (prev && prev.lat),
      lng: incoming.lng != null ? incoming.lng : (prev && prev.lng),
      source: incoming.source != null ? incoming.source : (prev && prev.source) || "",
      truckMinArea: incoming.truck_min_area != null ? incoming.truck_min_area : (prev && prev.truckMinArea),
      scaleFar: incoming.scale_far != null ? incoming.scale_far : (prev && prev.scaleFar),
      scaleNear: incoming.scale_near != null ? incoming.scale_near : (prev && prev.scaleNear),
      truckMinHeightRatio: incoming.truck_min_height_ratio != null ? incoming.truck_min_height_ratio : (prev && prev.truckMinHeightRatio),
      allowedDirections: incoming.allowed_directions !== undefined ? incoming.allowed_directions : (prev && prev.allowedDirections),
      zones: incoming.zones || (prev && prev.zones) || [],
      motor: (prev && prev.motor) || 0,
      mobil: (prev && prev.mobil) || 0,
      truk: (prev && prev.truk) || 0,
      byDirection: (prev && prev.byDirection) || {},
      occupancy: (prev && prev.occupancy) || 0,
      online: prev ? prev.online : false,
      status: (prev && prev.status) || "OFFLINE",
      streamStatus: (prev && prev.streamStatus) || null,
      staleSeconds: (prev && prev.staleSeconds) || null,
      startTime: (prev && prev.startTime) || 0,
      peakOccupancy: (prev && prev.peakOccupancy) || 0,
      hourlyCounts: (prev && prev.hourlyCounts) || {},
      slotCounts: (prev && prev.slotCounts) || {},
      sessionStarts: (prev && prev.sessionStarts) || [],
      avgPerHour: prev ? prev.avgPerHour : null,
      avgBasisLabel: (prev && prev.avgBasisLabel) || "",
    });
  });
  pruneRemovedNodes(validIds);
}

function mapNodePayload(id, incoming, prev) {
  return {
    id: id,
    nama: incoming.nama || (prev && prev.nama) || id,
    lat: incoming.lat != null ? incoming.lat : (prev && prev.lat),
    lng: incoming.lng != null ? incoming.lng : (prev && prev.lng),
    source: prev ? prev.source : "",
    truckMinArea: prev ? prev.truckMinArea : null,
    scaleFar: prev ? prev.scaleFar : null,
    scaleNear: prev ? prev.scaleNear : null,
    truckMinHeightRatio: prev ? prev.truckMinHeightRatio : null,
    allowedDirections: prev ? prev.allowedDirections : null,
    zones: incoming.zones || (prev && prev.zones) || [],
    motor: incoming.motor || 0,
    mobil: incoming.mobil || 0,
    truk: incoming.truk || 0,
    byDirection: incoming.by_direction != null
      ? incoming.by_direction : (prev && prev.byDirection) || {},
    occupancy: incoming.occupancy || 0,
    online: incoming.online != null
      ? Boolean(incoming.online) : (prev && prev.online) || false,
    status: incoming.status || (prev && prev.status) || "OFFLINE",
    streamStatus: incoming.stream_status ||
      (prev && prev.streamStatus) ||
      (incoming.online ? "LIVE" : "OFFLINE"),
    staleSeconds: incoming.stale_seconds != null
      ? Number(incoming.stale_seconds)
      : (prev && prev.staleSeconds) || null,
    startTime: incoming.start_time != null
      ? Number(incoming.start_time) : (prev && prev.startTime) || 0,
    peakOccupancy: incoming.peak_occupancy != null
      ? Number(incoming.peak_occupancy) : (prev && prev.peakOccupancy) || 0,
    hourlyCounts: incoming.hourly_counts != null
      ? incoming.hourly_counts : (prev && prev.hourlyCounts) || {},
    slotCounts: incoming.slot_counts != null
      ? incoming.slot_counts : (prev && prev.slotCounts) || {},
    sessionStarts: incoming.session_starts != null
      ? incoming.session_starts : (prev && prev.sessionStarts) || [],
    avgPerHour: incoming.avg_per_hour != null ? Number(incoming.avg_per_hour) : null,
    avgBasisLabel: incoming.avg_basis_label || "",
  };
}

function applyNodes(apiNodes) {
  const validIds = new Set(Object.keys(apiNodes));
  pruneRemovedNodes(validIds);
  Object.entries(apiNodes).forEach(([id, incoming]) => {
    nodes.set(id, mapNodePayload(id, incoming, nodes.get(id)));
  });

  upsertMarkers();
  renderMenu();
  if (hoverNodeId && nodes.has(hoverNodeId)) {
    updateHoverPreviewMeta(nodes.get(hoverNodeId));
  }
  if (selectedId && !selectedDate && nodes.has(selectedId)) {
    renderAnalytics(nodes.get(selectedId));
  }
  renderStreamHealth();
}

async function poll() {
  try {
    const res = await fetch(API_BASE + "/traffic-data", { cache: "no-store" });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const payload = await res.json();
    if (payload.date) todayWibDate = payload.date;
    backendError = null;
    initialLoaded = true;
    renderConnectionState();
    applyNodes(payload.nodes || {});
    if (Date.now() - lastDatesFetchAt > 30000) loadHistoryDates();
  } catch (err) {
    /* Backend unreachable: keep whatever is on screen. */
    backendError = (err && err.message) ? err.message : "Koneksi terputus";
    initialLoaded = true;
    renderConnectionState();
    renderMenu();
    renderStreamHealth();
  }
}

function retryConnection() {
  backendError = null;
  renderConnectionState();
  loadRegistry().catch(() => { });
  poll();
}

if (el.connRetryBtn) {
  el.connRetryBtn.addEventListener("click", retryConnection);
}

function tickClock() {
  const now = new Date();

  el.clockTime.textContent = now.toLocaleTimeString("id-ID", {
    hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false,
  });
  el.clockTime.dateTime = now.toISOString();

  el.clockDate.textContent = now.toLocaleDateString("id-ID", {
    weekday: "long", day: "numeric", month: "long", year: "numeric",
  });
}

function setCrudStatus(text, isError) {
  if (!el.crudStatus) return;
  el.crudStatus.textContent = text || "";
  el.crudStatus.classList.toggle("is-error", Boolean(isError));
}

function resetCrudForm(editNode) {
  crudEditingId = editNode ? editNode.id : null;
  if (editNode) {
    el.crudFormTitle.textContent = "Edit Simpang: " + (editNode.nama || editNode.id);
    el.crudModePill.textContent = "EDIT";
    el.crudNama.value = editNode.nama || "";
    el.crudId.value = editNode.id || "";
    el.crudId.disabled = true;
    el.crudSource.value = editNode.source || "";
    el.crudSource.required = false;
    el.crudSourceHint.hidden = false;
    el.crudLat.value = editNode.lat != null ? Number(editNode.lat).toFixed(6) : "";
    el.crudLng.value = editNode.lng != null ? Number(editNode.lng).toFixed(6) : "";
    el.crudTruckArea.value = editNode.truckMinArea != null ? editNode.truckMinArea : "";
    el.crudHeightRatio.value = editNode.truckMinHeightRatio != null ? editNode.truckMinHeightRatio : "";
    el.crudScaleFar.value = editNode.scaleFar != null ? editNode.scaleFar : "";
    el.crudScaleNear.value = editNode.scaleNear != null ? editNode.scaleNear : "";
    el.crudDirections.value = Array.isArray(editNode.allowedDirections) ? editNode.allowedDirections.join(", ") : "";
    el.crudSubmitBtn.textContent = "Simpan Perubahan";
  } else {
    el.crudFormTitle.textContent = "Tambah Simpang Baru";
    el.crudModePill.textContent = "BARU";
    el.crudNama.value = "";
    el.crudId.value = "";
    el.crudId.disabled = false;
    el.crudSource.value = "";
    el.crudSource.required = true;
    el.crudSourceHint.hidden = true;
    el.crudLat.value = "";
    el.crudLng.value = "";
    el.crudTruckArea.value = "";
    el.crudHeightRatio.value = "";
    el.crudScaleFar.value = "";
    el.crudScaleNear.value = "";
    el.crudDirections.value = "";
    el.crudSubmitBtn.textContent = "Tambah Simpang";
  }
  setCrudStatus("", false);
  closeAllFieldHelp();
  renderCrudList();
}

function renderCrudList() {
  if (!el.crudNodeList) return;
  const list = [...nodes.values()];
  if (!list.length) {
    el.crudNodeList.innerHTML = '<li class="menu-empty">Belum ada simpang terdaftar.</li>';
    return;
  }
  el.crudNodeList.innerHTML = list.map((node) => {
    const editingCls = node.id === crudEditingId ? " is-editing" : "";
    const coords = (node.lat != null && node.lng != null)
      ? Number(node.lat).toFixed(5) + ", " + Number(node.lng).toFixed(5)
      : "-";
    return (
      '<li class="crud-node-row' + editingCls + '" data-id="' + escapeHtml(node.id) + '">' +
      '<div class="crud-row-head">' +
      "<strong>" + escapeHtml(node.nama) + "</strong>" +
      "<code>" + escapeHtml(node.id) + "</code>" +
      "</div>" +
      '<span class="crud-row-coords">' + coords + "</span>" +
      '<div class="crud-row-actions">' +
      '<button type="button" class="crud-row-btn" data-action="edit">Edit</button>' +
      '<button type="button" class="crud-row-btn is-danger" data-action="delete">Hapus</button>' +
      "</div>" +
      "</li>"
    );
  }).join("");
}

function positionHelpPopover(wrap) {
  if (!wrap) return;
  const btn = wrap.querySelector(".field-help-btn");
  const pop = wrap.querySelector(".field-help-popover");
  if (!btn || !pop) return;

  const dialog = el.crudModal ? el.crudModal.querySelector(".crud-dialog") : null;
  const dRect = dialog ? dialog.getBoundingClientRect() : null;
  const vw = window.innerWidth || document.documentElement.clientWidth || 1280;
  const vh = window.innerHeight || document.documentElement.clientHeight || 720;
  const pad = 10;

  const boundLeft = Math.max(pad, (dRect ? dRect.left : 0) + pad);
  const boundRight = Math.min(vw - pad, (dRect ? dRect.right : vw) - pad);
  const availW = Math.max(180, boundRight - boundLeft);
  pop.style.maxWidth = Math.min(290, availW) + "px";

  const btnRect = btn.getBoundingClientRect();
  const popRect = pop.getBoundingClientRect();
  const popW = popRect.width || Math.min(290, availW);
  const popH = popRect.height || 88;

  let left = btnRect.left + btnRect.width / 2 - popW / 2;
  left = Math.max(boundLeft, Math.min(boundRight - popW, left));

  let top = btnRect.top - popH - 8;
  if (top < pad) {
    top = btnRect.bottom + 8;
  }
  top = Math.max(pad, Math.min(vh - popH - pad, top));

  pop.style.left = Math.round(left) + "px";
  pop.style.top = Math.round(top) + "px";
}

function closeAllFieldHelp(exceptWrap) {
  if (!el.crudModal) return;
  el.crudModal.querySelectorAll(".field-help.is-open").forEach((wrap) => {
    if (exceptWrap && wrap === exceptWrap) return;
    wrap.classList.remove("is-open");
    const btn = wrap.querySelector(".field-help-btn");
    if (btn) btn.setAttribute("aria-expanded", "false");
  });
}

function hasOpenFieldHelp() {
  return Boolean(el.crudModal && el.crudModal.querySelector(".field-help.is-open"));
}

function dismissActiveFieldHelp() {
  if (!el.crudModal) return false;
  let dismissed = false;
  el.crudModal.querySelectorAll(".field-help").forEach((wrap) => {
    const btn = wrap.querySelector(".field-help-btn");
    const isOpen = wrap.classList.contains("is-open");
    const isFocused = btn && document.activeElement === btn;
    const isHovered = btn && btn.matches(":hover");
    if (isOpen || ((isFocused || isHovered) && !wrap.classList.contains("is-dismissed"))) {
      wrap.classList.remove("is-open");
      if (btn) btn.setAttribute("aria-expanded", "false");
      if (isFocused || isHovered) wrap.classList.add("is-dismissed");
      dismissed = true;
    }
  });
  return dismissed;
}

function crudFocusableElements() {
  if (!el.crudModal) return [];
  const sel = 'a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), summary, [tabindex]:not([tabindex="-1"])';
  return [...el.crudModal.querySelectorAll(sel)].filter((node) => {
    return node.offsetParent !== null && !node.closest("[hidden]");
  });
}

async function openCrudModal(editId) {
  if (!el.crudModal) return;
  hideHoverPreview();
  crudTriggerEl = document.activeElement;
  try {
    await loadRegistry();
  } catch (err) {
    /* keep existing cached nodes */
  }
  const target = editId && nodes.has(editId) ? nodes.get(editId) : null;
  resetCrudForm(target);
  el.crudModal.hidden = false;
  const focusTarget = el.crudNama || crudFocusableElements()[0];
  if (focusTarget && typeof focusTarget.focus === "function") focusTarget.focus();
}

function closeCrudModal(restoreFocus = true) {
  if (!el.crudModal) return;
  closeAllFieldHelp();
  el.crudModal.hidden = true;
  if (restoreFocus && crudTriggerEl && typeof crudTriggerEl.focus === "function") {
    crudTriggerEl.focus();
  }
  if (restoreFocus) crudTriggerEl = null;
}

function updatePickCoords(lat, lng) {
  pickMode.lat = Number(lat);
  pickMode.lng = Number(lng);
  el.pickCoordReadout.textContent =
    pickMode.lat.toFixed(6) + ", " + pickMode.lng.toFixed(6);
  el.pickConfirmBtn.disabled = false;
  if (!pickMode.marker && map) {
    const icon = L.divIcon({
      className: "pick-preview-marker",
      html: '<div class="pick-preview-pin"></div>',
      iconSize: [20, 20],
      iconAnchor: [10, 10],
    });
    pickMode.marker = L.marker([pickMode.lat, pickMode.lng], {
      icon: icon,
      draggable: true,
    }).addTo(map);
    pickMode.marker.on("dragend", () => {
      const pos = pickMode.marker.getLatLng();
      updatePickCoords(pos.lat, pos.lng);
    });
  } else if (pickMode.marker) {
    pickMode.marker.setLatLng([pickMode.lat, pickMode.lng]);
  }
}

function onPickMapClick(ev) {
  if (!pickMode.active) return;
  updatePickCoords(ev.latlng.lat, ev.latlng.lng);
}

function startPickMode() {
  if (!map) return;
  hideHoverPreview();
  pickMode.active = true;
  pickMode.prevLat = el.crudLat.value;
  pickMode.prevLng = el.crudLng.value;
  pickMode.lat = null;
  pickMode.lng = null;

  closeCrudModal(false);
  const mapEl = byId("map");
  if (mapEl) mapEl.classList.add("is-picking-location");
  el.mapPickBanner.hidden = false;
  el.pickCoordReadout.textContent = "Belum dipilih";
  el.pickConfirmBtn.disabled = true;

  const initLat = Number(pickMode.prevLat);
  const initLng = Number(pickMode.prevLng);
  if (Number.isFinite(initLat) && Number.isFinite(initLng) && pickMode.prevLat !== "" && pickMode.prevLng !== "") {
    updatePickCoords(initLat, initLng);
    map.panTo([initLat, initLng]);
  }
  map.on("click", onPickMapClick);
}

function finishPickMode(applyCoords) {
  if (!pickMode.active) return;
  pickMode.active = false;
  const mapEl = byId("map");
  if (mapEl) mapEl.classList.remove("is-picking-location");
  el.mapPickBanner.hidden = true;
  if (map) map.off("click", onPickMapClick);
  if (pickMode.marker) {
    if (map) pickMode.marker.removeFrom(map);
    pickMode.marker = null;
  }
  if (applyCoords && pickMode.lat != null && pickMode.lng != null) {
    el.crudLat.value = pickMode.lat.toFixed(6);
    el.crudLng.value = pickMode.lng.toFixed(6);
  } else {
    el.crudLat.value = pickMode.prevLat;
    el.crudLng.value = pickMode.prevLng;
  }
  el.crudModal.hidden = false;
  if (el.crudLat) el.crudLat.focus();
}

if (el.manageNodesBtn) el.manageNodesBtn.addEventListener("click", () => openCrudModal(null));
if (el.addNodeQuickBtn) el.addNodeQuickBtn.addEventListener("click", () => openCrudModal(null));
if (el.crudCloseBtn) el.crudCloseBtn.addEventListener("click", closeCrudModal);
if (el.crudCancelBtn) el.crudCancelBtn.addEventListener("click", closeCrudModal);
if (el.crudNewBtn) el.crudNewBtn.addEventListener("click", () => resetCrudForm(null));
if (el.crudPickMapBtn) el.crudPickMapBtn.addEventListener("click", startPickMode);
if (el.pickConfirmBtn) el.pickConfirmBtn.addEventListener("click", () => finishPickMode(true));
if (el.pickCancelBtn) el.pickCancelBtn.addEventListener("click", () => finishPickMode(false));

if (el.crudModal) {
  el.crudModal.addEventListener("click", (event) => {
    if (hasOpenFieldHelp() && !event.target.closest(".field-help")) {
      closeAllFieldHelp();
      return;
    }
    if (event.target === el.crudModal) closeCrudModal();
  });
  el.crudModal.addEventListener("keydown", (event) => {
    if (event.key !== "Tab" || el.crudModal.hidden) return;
    const focusables = crudFocusableElements();
    if (!focusables.length) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  });
}

if (el.crudForm) {
  el.crudForm.addEventListener("click", (event) => {
    const btn = event.target.closest(".field-help-btn");
    if (!btn) return;
    event.stopPropagation();
    const wrap = btn.closest(".field-help");
    if (!wrap) return;
    const willOpen = !wrap.classList.contains("is-open");
    closeAllFieldHelp(wrap);
    wrap.classList.toggle("is-open", willOpen);
    wrap.classList.toggle("is-dismissed", !willOpen);
    btn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    if (willOpen) positionHelpPopover(wrap);
  });

  el.crudForm.addEventListener("mouseover", (event) => {
    const btn = event.target.closest(".field-help-btn");
    if (!btn) return;
    const wrap = btn.closest(".field-help");
    if (wrap) positionHelpPopover(wrap);
  });

  el.crudForm.addEventListener("mouseout", (event) => {
    const btn = event.target.closest(".field-help-btn");
    if (!btn) return;
    const wrap = btn.closest(".field-help");
    if (wrap && !wrap.contains(event.relatedTarget)) {
      wrap.classList.remove("is-dismissed");
    }
  });

  el.crudForm.addEventListener("focusin", (event) => {
    const btn = event.target.closest(".field-help-btn");
    if (!btn) return;
    const wrap = btn.closest(".field-help");
    if (!wrap) return;
    wrap.classList.remove("is-dismissed");
    positionHelpPopover(wrap);
  });

  el.crudForm.addEventListener("focusout", (event) => {
    const btn = event.target.closest(".field-help-btn");
    if (!btn) return;
    const wrap = btn.closest(".field-help");
    if (wrap) wrap.classList.remove("is-dismissed");
  });

  el.crudForm.addEventListener("scroll", () => {
    const openWrap = el.crudForm.querySelector(".field-help.is-open");
    if (!openWrap) return;
    const btn = openWrap.querySelector(".field-help-btn");
    const formRect = el.crudForm.getBoundingClientRect();
    const btnRect = btn ? btn.getBoundingClientRect() : null;
    if (!btnRect || btnRect.bottom < formRect.top || btnRect.top > formRect.bottom) {
      closeAllFieldHelp();
    } else {
      positionHelpPopover(openWrap);
    }
  }, { passive: true });

  const crudAdvanced = el.crudForm.querySelector(".crud-advanced");
  if (crudAdvanced) {
    crudAdvanced.addEventListener("toggle", () => {
      if (!crudAdvanced.open) closeAllFieldHelp();
    });
  }
}

if (el.crudNodeList) {
  el.crudNodeList.addEventListener("click", async (event) => {
    const btn = event.target.closest("button[data-action]");
    const row = event.target.closest(".crud-node-row");
    if (!btn || !row) return;
    const nodeId = row.dataset.id;
    const action = btn.dataset.action;
    if (action === "edit") {
      resetCrudForm(nodes.get(nodeId));
      return;
    }
    if (action === "delete") {
      if (!btn.classList.contains("is-armed")) {
        el.crudNodeList.querySelectorAll('button[data-action="delete"].is-armed').forEach((other) => {
          other.classList.remove("is-armed");
          other.textContent = "Hapus";
        });
        btn.classList.add("is-armed");
        btn.textContent = "Yakin Hapus?";
        return;
      }
      const target = nodes.get(nodeId);
      const label = (target && target.nama) || nodeId;
      btn.disabled = true;
      setCrudStatus("Menghapus simpang...", false);
      try {
        const res = await postControlFetch(
          API_BASE + "/nodes/" + encodeURIComponent(nodeId),
          { method: "DELETE" },
          true
        );
        if (res.status === 401) throw new Error("API Key diperlukan / tidak valid (401)");
        if (!res.ok) {
          const errBody = await res.json().catch(() => ({}));
          throw new Error(errBody.detail || ("HTTP " + res.status));
        }
        await loadRegistry();
        await poll();
        if (crudEditingId === nodeId) resetCrudForm(null);
        else renderCrudList();
        setCrudStatus('Simpang "' + label + '" dihapus.', false);
      } catch (err) {
        btn.disabled = false;
        btn.classList.remove("is-armed");
        btn.textContent = "Hapus";
        setCrudStatus("Gagal menghapus: " + err.message, true);
      }
    }
  });
}

if (el.crudForm) {
  el.crudForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const payload = {
      nama: el.crudNama.value.trim(),
      lat: Number(el.crudLat.value),
      lng: Number(el.crudLng.value),
    };
    if (!crudEditingId && el.crudId.value.trim()) {
      payload.id = el.crudId.value.trim();
    }
    const srcVal = el.crudSource.value.trim();
    if (!crudEditingId || (srcVal && !srcVal.includes("***:***@"))) {
      payload.source = srcVal;
    }
    if (el.crudTruckArea.value.trim() !== "") {
      payload.truck_min_area = Number(el.crudTruckArea.value);
    }
    if (el.crudScaleFar.value.trim() !== "") {
      payload.scale_far = Number(el.crudScaleFar.value);
    }
    if (el.crudScaleNear.value.trim() !== "") {
      payload.scale_near = Number(el.crudScaleNear.value);
    }
    if (el.crudHeightRatio.value.trim() !== "") {
      payload.truck_min_height_ratio = Number(el.crudHeightRatio.value);
    }
    const dirRaw = el.crudDirections.value.trim();
    if (dirRaw) {
      payload.allowed_directions = dirRaw.split(",").map((s) => s.trim()).filter(Boolean);
    } else if (crudEditingId) {
      payload.allowed_directions = [];
    }

    el.crudSubmitBtn.disabled = true;
    setCrudStatus("Menyimpan simpang...", false);
    try {
      const isEdit = Boolean(crudEditingId);
      const url = isEdit
        ? API_BASE + "/nodes/" + encodeURIComponent(crudEditingId)
        : API_BASE + "/nodes";
      const res = await postControlFetch(
        url,
        {
          method: isEdit ? "PUT" : "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
        true
      );
      if (res.status === 401) throw new Error("API Key diperlukan / tidak valid (401)");
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(body.detail || ("HTTP " + res.status));
      await loadRegistry();
      await poll();
      const savedId = body.node && body.node.id;
      resetCrudForm(savedId ? nodes.get(savedId) : null);
      if (savedId && nodes.has(savedId) && map) {
        const savedNode = nodes.get(savedId);
        if (savedNode.lat != null && savedNode.lng != null) {
          map.panTo([savedNode.lat, savedNode.lng]);
        }
      }
      setCrudStatus(isEdit ? "Perubahan simpang disimpan." : "Simpang baru ditambahkan.", false);
    } catch (err) {
      setCrudStatus("Gagal menyimpan: " + err.message, true);
    } finally {
      el.crudSubmitBtn.disabled = false;
    }
  });
}

function applyTheme(theme, persist) {
  const next = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  if (el.themeToggleBtn && el.themeToggleLabel) {
    const isLight = next === "light";
    el.themeToggleBtn.setAttribute("aria-pressed", isLight ? "true" : "false");
    el.themeToggleBtn.setAttribute("aria-label", isLight ? "Ganti ke mode malam" : "Ganti ke mode siang");
    el.themeToggleLabel.textContent = isLight ? "NIGHT GRID" : "DAYLIGHT";
  }
  if (persist) {
    try { localStorage.setItem("atcs_theme", next); } catch (err) { }
  }
  if (zoneDraw.active) scheduleZonePreview();
}

if (el.themeToggleBtn) {
  el.themeToggleBtn.addEventListener("click", () => {
    const current = document.documentElement.dataset.theme === "light" ? "light" : "dark";
    applyTheme(current === "light" ? "dark" : "light", true);
  });
}

function isMobileViewport() {
  return window.matchMedia("(max-width: 860px)").matches;
}

function setMobileRailOpen(open) {
  document.body.classList.toggle("mobile-rail-open", Boolean(open));
  if (el.railBackdrop) el.railBackdrop.hidden = !open;
  if (isMobileViewport() && el.railOpenBtn) {
    el.railOpenBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }
}

function setDesktopRailCollapsed(collapsed) {
  document.body.classList.toggle("rail-collapsed", Boolean(collapsed));
  if (!isMobileViewport() && el.dirReopenBtn) {
    el.dirReopenBtn.setAttribute("aria-expanded", collapsed ? "false" : "true");
  }
  setTimeout(() => { if (map) map.invalidateSize(); }, 220);
}

if (el.navMapBtn) {
  el.navMapBtn.addEventListener("click", () => {
    setMobileRailOpen(false);
    if (el.viewCount.classList.contains("is-visible")) {
      closeCalendar();
      selectedDate = null;
      showView("map");
    }
  });
}

if (el.navCountBtn) {
  el.navCountBtn.addEventListener("click", () => {
    setMobileRailOpen(false);
    if (el.viewCount.classList.contains("is-visible")) return;
    const targetId = (selectedId && nodes.has(selectedId))
      ? selectedId
      : (nodes.keys().next().value || null);
    if (targetId) openCounting(targetId);
  });
}

if (el.navCrudBtn) {
  el.navCrudBtn.addEventListener("click", () => {
    setMobileRailOpen(false);
    openCrudModal(null);
  });
}

if (el.fitMapBtn) {
  el.fitMapBtn.addEventListener("click", () => {
    if (!map) return;
    const pts = [...nodes.values()]
      .filter((n) => n.lat != null && n.lng != null)
      .map((n) => [n.lat, n.lng]);
    if (pts.length >= 2) {
      map.fitBounds(pts, { padding: [48, 48], maxZoom: 15 });
    } else if (pts.length === 1) {
      map.setView(pts[0], 15);
    } else {
      map.setView(MAP_CENTER, MAP_ZOOM);
    }
  });
}

if (el.dirReopenBtn) {
  el.dirReopenBtn.addEventListener("click", () => setDesktopRailCollapsed(false));
}

if (el.railOpenBtn) {
  el.railOpenBtn.addEventListener("click", () => {
    if (el.viewCount.classList.contains("is-visible")) {
      closeCalendar();
      selectedDate = null;
      showView("map");
    }
    const nextOpen = !document.body.classList.contains("mobile-rail-open");
    setMobileRailOpen(nextOpen);
    if (nextOpen && el.nodeSearch) el.nodeSearch.focus();
  });
}

if (el.railCloseBtn) {
  el.railCloseBtn.addEventListener("click", () => {
    if (isMobileViewport()) {
      setMobileRailOpen(false);
      if (el.railOpenBtn) el.railOpenBtn.focus();
    } else {
      setDesktopRailCollapsed(true);
      if (el.dirReopenBtn) el.dirReopenBtn.focus();
    }
  });
}

if (el.railBackdrop) {
  el.railBackdrop.addEventListener("click", () => setMobileRailOpen(false));
}

if (el.nodeSearch) {
  el.nodeSearch.addEventListener("input", () => {
    searchQuery = el.nodeSearch.value || "";
    if (el.nodeSearchClear) el.nodeSearchClear.hidden = searchQuery.length === 0;
    upsertMarkers();
    renderMenu();
  });
}

if (el.nodeSearchClear) {
  el.nodeSearchClear.addEventListener("click", () => {
    searchQuery = "";
    if (el.nodeSearch) {
      el.nodeSearch.value = "";
      el.nodeSearch.focus();
    }
    el.nodeSearchClear.hidden = true;
    upsertMarkers();
    renderMenu();
  });
}

async function boot() {
  applyTheme(document.documentElement.dataset.theme || "dark", false);
  tickClock();
  setInterval(tickClock, 1000);

  try {
    initMap();
  } catch (err) {
    console.warn("[ATCS] map init failed (Leaflet CDN blocked?):", err.message);
  }

  try {
    await loadRegistry();
  } catch (err) {
    console.warn("[ATCS] node registry unavailable, retrying via poll:", err.message);
  }

  try {
    upsertMarkers();
    renderMenu();
    renderStreamHealth();
  } catch (err) {
    console.warn("[ATCS] initial render failed:", err.message);
  }

  poll();
  setInterval(poll, POLL_MS);
}

boot();
