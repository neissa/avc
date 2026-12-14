"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Crosshair,
  Eye,
  EyeOff,
  Hand,
  Layers,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Ruler,
  Sliders,
  Target,
  ZoomIn,
  ZoomOut,
  Contrast,
} from "lucide-react";
import { fetchSliceData } from "@/lib/api";
import type { PatientCaseDetail, SliceDataResponse } from "@/types/medical";

import type { FocusTarget } from "@/components/AnalysisPanel";
import MedicalTooltip from "@/components/MedicalTooltip";

interface DicomViewerProps {
  patientCase: PatientCaseDetail;
  sliceIndex: number;
  focusTarget?: FocusTarget | null;
  onSliceChange: (idx: number) => void;
}

interface DecodedSlice {
  meta: SliceDataResponse;
  pixels: Int16Array;
  mask: Uint8Array | null;
}

type ToolMode = "probe" | "ruler" | "pan";

const SUBTYPE_COLORS: Record<number, { rgb: [number, number, number]; code: string; hex: string; isChronic?: boolean }> = {
  1: { rgb: [239, 68, 68], code: "IPH", hex: "#ef4444" },
  2: { rgb: [249, 115, 22], code: "IVH", hex: "#f97316" },
  3: { rgb: [234, 179, 8], code: "SAH", hex: "#eab308" },
  4: { rgb: [168, 85, 247], code: "SDH", hex: "#a855f7" },
  5: { rgb: [6, 182, 212], code: "EDH", hex: "#06b6d4" },
  6: { rgb: [236, 72, 153], code: "CMB", hex: "#ec4899", isChronic: true },
  7: { rgb: [20, 184, 166], code: "cSS", hex: "#14b8a6", isChronic: true },
  8: { rgb: [99, 102, 241], code: "Séquelle", hex: "#6366f1", isChronic: true },
  9: { rgb: [56, 189, 248], code: "WMH", hex: "#38bdf8", isChronic: true },
};

const CT_PRESETS = [
  { id: "brain", label: "Cerveau", ww: 80, wl: 40 },
  { id: "stroke", label: "Sang / AVC", ww: 150, wl: 50 },
  { id: "subdural", label: "Sous-dural", ww: 200, wl: 80 },
  { id: "bone", label: "Os", ww: 2500, wl: 500 },
];

function decodeBase64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes;
}

function decodeSliceResponse(resp: SliceDataResponse): DecodedSlice {
  const pixBytes = decodeBase64ToBytes(resp.pixels_int16_b64);
  const pixels = new Int16Array(pixBytes.buffer, pixBytes.byteOffset, Math.floor(pixBytes.byteLength / 2));
  const mask = resp.mask_uint8_b64 ? decodeBase64ToBytes(resp.mask_uint8_b64) : null;
  return { meta: resp, pixels, mask };
}

export default function DicomViewer({
  patientCase,
  sliceIndex,
  focusTarget,
  onSliceChange,
}: DicomViewerProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const cacheRef = useRef<Map<string, DecodedSlice>>(new Map());

  const [currentSlice, setCurrentSlice] = useState<DecodedSlice | null>(null);
  const [loadingSlice, setLoadingSlice] = useState(false);

  // Window / Level state
  const [ww, setWw] = useState<number>(patientCase.default_window_width || 80);
  const [wl, setWl] = useState<number>(patientCase.default_window_level || 40);
  const [activePreset, setActivePreset] = useState<string>("default");
  const [invertGray, setInvertGray] = useState(false);

  // Overlays & Tools
  const [showMask, setShowMask] = useState(true);
  const [showChronicMask, setShowChronicMask] = useState(true);
  const [maskOpacity, setMaskOpacity] = useState(0.48);
  const [showMidline, setShowMidline] = useState(true);
  const [toolMode, setToolMode] = useState<ToolMode>("probe");
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPlaying, setIsPlaying] = useState(false);

  // Cursor HU / SI probe
  const [probe, setProbe] = useState<{ x: number; y: number; value: number; subtype: string | null } | null>(
    null
  );

  // Ruler measurement in image coordinates
  const [ruler, setRuler] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(null);
  const dragStateRef = useRef<{
    dragging: boolean;
    mode: ToolMode;
    startClientX: number;
    startClientY: number;
    startPanX: number;
    startPanY: number;
  }>({ dragging: false, mode: "probe", startClientX: 0, startClientY: 0, startPanX: 0, startPanY: 0 });

  // Reset view when switching patient cases
  useEffect(() => {
    setWw(patientCase.default_window_width || (patientCase.modality === "CT" ? 80 : 750));
    setWl(patientCase.default_window_level || (patientCase.modality === "CT" ? 40 : 400));
    setActivePreset(patientCase.modality === "CT" ? "brain" : "auto");
    setZoom(1.0);
    setPan({ x: 0, y: 0 });
    setRuler(null);
    setProbe(null);
    setIsPlaying(false);
    cacheRef.current.clear();
  }, [patientCase.id, patientCase.default_window_width, patientCase.default_window_level, patientCase.modality]);

  // Fetch current slice + prefetch neighbors
  const loadSlice = useCallback(
    async (idx: number, isMain: boolean) => {
      const key = `${patientCase.id}:${patientCase.latest_analysis?.id || "raw"}:${idx}`;
      const cached = cacheRef.current.get(key);
      if (cached) {
        if (isMain) setCurrentSlice(cached);
        return;
      }
      if (isMain) setLoadingSlice(true);
      try {
        const resp = await fetchSliceData(patientCase.id, idx);
        const decoded = decodeSliceResponse(resp);
        cacheRef.current.set(key, decoded);
        if (isMain) setCurrentSlice(decoded);
      } catch (err) {
        console.error("Erreur chargement coupe DICOM:", err);
      } finally {
        if (isMain) setLoadingSlice(false);
      }
    },
    [patientCase.id, patientCase.latest_analysis?.id]
  );

  useEffect(() => {
    loadSlice(sliceIndex, true);
    // Prefetch adjacent slices for smooth scrolling
    if (sliceIndex + 1 < patientCase.num_slices) loadSlice(sliceIndex + 1, false);
    if (sliceIndex - 1 >= 0) loadSlice(sliceIndex - 1, false);
  }, [sliceIndex, patientCase.num_slices, loadSlice]);

  // Cine playback
  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      onSliceChange((sliceIndex + 1) % Math.max(1, patientCase.num_slices));
    }, 180);
    return () => window.clearInterval(timer);
  }, [isPlaying, sliceIndex, patientCase.num_slices, onSliceChange]);

  // Keyboard navigation
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "ArrowUp" || e.key === "ArrowRight") {
        e.preventDefault();
        onSliceChange(Math.min(patientCase.num_slices - 1, sliceIndex + 1));
      } else if (e.key === "ArrowDown" || e.key === "ArrowLeft") {
        e.preventDefault();
        onSliceChange(Math.max(0, sliceIndex - 1));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [sliceIndex, patientCase.num_slices, onSliceChange]);

  // Render 16-bit slice + AI mask + midline + ruler onto Canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !currentSlice) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const { rows, cols } = currentSlice.meta;
    const displaySize = 512;
    if (canvas.width !== displaySize || canvas.height !== displaySize) {
      canvas.width = displaySize;
      canvas.height = displaySize;
    }

    if (!offscreenRef.current) {
      offscreenRef.current = document.createElement("canvas");
    }
    const off = offscreenRef.current;
    if (off.width !== cols || off.height !== rows) {
      off.width = cols;
      off.height = rows;
    }
    const offCtx = off.getContext("2d");
    if (!offCtx) return;

    const imgData = offCtx.createImageData(cols, rows);
    const out = imgData.data;
    const pixels = currentSlice.pixels;
    const mask = showMask || showChronicMask ? currentSlice.mask : null;

    const lo = wl - ww / 2.0;
    const invWw = 1.0 / Math.max(1.0, ww);
    const alpha = maskOpacity;

    for (let i = 0; i < pixels.length; i++) {
      let norm = (pixels[i] - lo) * invWw;
      if (norm < 0) norm = 0;
      else if (norm > 1) norm = 1;
      let g = Math.round(norm * 255);
      if (invertGray) g = 255 - g;

      let r = g;
      let gr = g;
      let b = g;

      if (mask) {
        const lbl = mask[i];
        const info = lbl > 0 ? SUBTYPE_COLORS[lbl] : undefined;
        const shouldDraw = info && (info.isChronic ? showChronicMask : showMask);
        if (shouldDraw && info) {
          const [cr, cg, cb] = info.rgb;
          // Boost contour pixels slightly for crisp delineation
          const x = i % cols;
          const y = (i - x) / cols;
          const isEdge =
            (x > 0 && mask[i - 1] !== lbl) ||
            (x < cols - 1 && mask[i + 1] !== lbl) ||
            (y > 0 && mask[i - cols] !== lbl) ||
            (y < rows - 1 && mask[i + cols] !== lbl);
          const a = isEdge ? Math.min(0.95, alpha + 0.35) : alpha;
          const oma = 1.0 - a;
          r = Math.round(oma * r + a * cr);
          gr = Math.round(oma * gr + a * cg);
          b = Math.round(oma * b + a * cb);
        }
      }

      const p = i * 4;
      out[p] = r;
      out[p + 1] = gr;
      out[p + 2] = b;
      out[p + 3] = 255;
    }

    offCtx.putImageData(imgData, 0, 0);

    // Clear and draw with zoom & pan
    ctx.fillStyle = "#04070d";
    ctx.fillRect(0, 0, displaySize, displaySize);

    ctx.save();
    ctx.translate(displaySize / 2 + pan.x, displaySize / 2 + pan.y);
    ctx.scale(zoom, zoom);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, -displaySize / 2, -displaySize / 2, displaySize, displaySize);

    const scaleX = displaySize / cols;
    const scaleY = displaySize / rows;
    const toCanvasX = (ix: number) => ix * scaleX - displaySize / 2;
    const toCanvasY = (iy: number) => iy * scaleY - displaySize / 2;

    // Midline Shift overlay
    const mls = currentSlice.meta.midline_overlay;
    if (showMidline && mls) {
      const ix = toCanvasX(mls.ideal_x);
      const sx = toCanvasX(mls.shifted_x);
      const yt = toCanvasY(mls.y_top);
      const yb = toCanvasY(mls.y_bottom);

      ctx.save();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      ctx.lineWidth = 1.4 / zoom;
      ctx.setLineDash([6 / zoom, 4 / zoom]);
      ctx.beginPath();
      ctx.moveTo(ix, yt);
      ctx.lineTo(ix, yb);
      ctx.stroke();

      if (Math.abs(mls.shifted_x - mls.ideal_x) >= 0.8) {
        ctx.setLineDash([]);
        ctx.strokeStyle = "rgba(251, 191, 36, 0.95)";
        ctx.lineWidth = 2.0 / zoom;
        ctx.beginPath();
        ctx.moveTo(sx, yt);
        ctx.lineTo(sx, yb);
        ctx.stroke();

        // Horizontal shift arrow in middle
        const ym = (yt + yb) / 2;
        ctx.strokeStyle = "#f59e0b";
        ctx.beginPath();
        ctx.moveTo(ix, ym);
        ctx.lineTo(sx, ym);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Physical ruler overlay (mm)
    if (ruler) {
      const rx1 = toCanvasX(ruler.x1);
      const ry1 = toCanvasY(ruler.y1);
      const rx2 = toCanvasX(ruler.x2);
      const ry2 = toCanvasY(ruler.y2);
      const dxMm = (ruler.x2 - ruler.x1) * currentSlice.meta.pixel_spacing_x;
      const dyMm = (ruler.y2 - ruler.y1) * currentSlice.meta.pixel_spacing_y;
      const distMm = Math.hypot(dxMm, dyMm);

      ctx.save();
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2 / zoom;
      ctx.beginPath();
      ctx.moveTo(rx1, ry1);
      ctx.lineTo(rx2, ry2);
      ctx.stroke();

      ctx.fillStyle = "#22d3ee";
      for (const [px, py] of [
        [rx1, ry1],
        [rx2, ry2],
      ]) {
        ctx.beginPath();
        ctx.arc(px, py, 3.5 / zoom, 0, Math.PI * 2);
        ctx.fill();
      }

      const label = `${distMm.toFixed(1)} mm`;
      const mx = (rx1 + rx2) / 2;
      const my = (ry1 + ry2) / 2 - 10 / zoom;
      ctx.font = `600 ${12 / zoom}px Inter, sans-serif`;
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = "rgba(9, 13, 22, 0.85)";
      ctx.fillRect(mx - tw / 2 - 5 / zoom, my - 11 / zoom, tw + 10 / zoom, 16 / zoom);
      ctx.fillStyle = "#67e8f9";
      ctx.fillText(label, mx - tw / 2, my + 1 / zoom);
      ctx.restore();
    }

    // Focused lesion targeting reticle when user clicks a detected hemorrhage
    if (focusTarget && focusTarget.sliceIndex === sliceIndex) {
      const fx = toCanvasX(focusTarget.x);
      const fy = toCanvasY(focusTarget.y);
      const r = 18 / zoom;

      ctx.save();
      ctx.strokeStyle = focusTarget.color || "#38bdf8";
      ctx.lineWidth = 2 / zoom;
      ctx.beginPath();
      ctx.arc(fx, fy, r, 0, Math.PI * 2);
      ctx.stroke();

      // Crosshair ticks
      const tick = 7 / zoom;
      ctx.beginPath();
      ctx.moveTo(fx - r - tick, fy);
      ctx.lineTo(fx - r + 3 / zoom, fy);
      ctx.moveTo(fx + r - 3 / zoom, fy);
      ctx.lineTo(fx + r + tick, fy);
      ctx.moveTo(fx, fy - r - tick);
      ctx.lineTo(fx, fy - r + 3 / zoom);
      ctx.moveTo(fx, fy + r - 3 / zoom);
      ctx.lineTo(fx, fy + r + tick);
      ctx.stroke();

      // Tag pill above reticle
      ctx.font = `600 ${11 / zoom}px Inter, sans-serif`;
      const tw = ctx.measureText(focusTarget.label).width;
      const lx = fx - tw / 2;
      const ly = fy - r - 12 / zoom;
      ctx.fillStyle = "rgba(9, 13, 22, 0.88)";
      ctx.fillRect(lx - 5 / zoom, ly - 10 / zoom, tw + 10 / zoom, 15 / zoom);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(focusTarget.label, lx, ly + 1 / zoom);
      ctx.restore();
    }

    ctx.restore();
  }, [currentSlice, ww, wl, invertGray, showMask, showChronicMask, maskOpacity, showMidline, zoom, pan, ruler, focusTarget, sliceIndex]);

  // Convert pointer event to image pixel coordinates
  const clientToImageCoords = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || !currentSlice) return null;
    const rect = canvas.getBoundingClientRect();
    const displaySize = canvas.width;
    const cx = ((e.clientX - rect.left) / rect.width) * displaySize;
    const cy = ((e.clientY - rect.top) / rect.height) * displaySize;

    const unzoomedX = (cx - displaySize / 2 - pan.x) / zoom + displaySize / 2;
    const unzoomedY = (cy - displaySize / 2 - pan.y) / zoom + displaySize / 2;

    const ix = Math.floor((unzoomedX / displaySize) * currentSlice.meta.cols);
    const iy = Math.floor((unzoomedY / displaySize) * currentSlice.meta.rows);
    if (ix < 0 || ix >= currentSlice.meta.cols || iy < 0 || iy >= currentSlice.meta.rows) {
      return null;
    }
    return { ix, iy };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (toolMode === "pan") {
      dragStateRef.current = {
        dragging: true,
        mode: "pan",
        startClientX: e.clientX,
        startClientY: e.clientY,
        startPanX: pan.x,
        startPanY: pan.y,
      };
    } else if (toolMode === "ruler") {
      const coords = clientToImageCoords(e);
      if (!coords) return;
      dragStateRef.current = {
        dragging: true,
        mode: "ruler",
        startClientX: e.clientX,
        startClientY: e.clientY,
        startPanX: 0,
        startPanY: 0,
      };
      setRuler({ x1: coords.ix, y1: coords.iy, x2: coords.ix, y2: coords.iy });
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const drag = dragStateRef.current;
    if (drag.dragging && drag.mode === "pan") {
      setPan({
        x: drag.startPanX + (e.clientX - drag.startClientX),
        y: drag.startPanY + (e.clientY - drag.startClientY),
      });
      return;
    }
    const coords = clientToImageCoords(e);
    if (!coords || !currentSlice) {
      setProbe(null);
      return;
    }
    if (drag.dragging && drag.mode === "ruler") {
      setRuler((prev) => (prev ? { ...prev, x2: coords.ix, y2: coords.iy } : null));
    }
    const idx = coords.iy * currentSlice.meta.cols + coords.ix;
    const val = currentSlice.pixels[idx];
    const lbl = currentSlice.mask ? currentSlice.mask[idx] : 0;
    setProbe({
      x: coords.ix,
      y: coords.iy,
      value: val,
      subtype: lbl > 0 && SUBTYPE_COLORS[lbl] ? SUBTYPE_COLORS[lbl].code : null,
    });
  };

  const handleMouseUp = () => {
    dragStateRef.current.dragging = false;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const delta = e.deltaY > 0 ? 1 : -1;
    const next = Math.max(0, Math.min(patientCase.num_slices - 1, sliceIndex + delta));
    if (next !== sliceIndex) onSliceChange(next);
  };

  const applyMriPreset = (preset: "auto" | "high" | "suscept") => {
    const baseWw = patientCase.default_window_width || 760;
    const baseWl = patientCase.default_window_level || 420;
    setActivePreset(preset);
    if (preset === "auto") {
      setWw(baseWw);
      setWl(baseWl);
    } else if (preset === "high") {
      setWw(Math.round(baseWw * 0.65));
      setWl(baseWl);
    } else {
      setWw(Math.round(baseWw * 0.5));
      setWl(Math.round(baseWl * 0.72));
    }
  };

  const sliceMetrics = patientCase.latest_analysis?.slice_metrics || [];
  const maxSliceArea = useMemo(
    () => Math.max(10, ...sliceMetrics.map((m) => m.hemorrhage_area_mm2)),
    [sliceMetrics]
  );

  const keySlice = patientCase.latest_analysis?.key_slice_index ?? Math.floor(patientCase.num_slices / 2);

  return (
    <div className="flex h-full flex-col rounded-xl border border-pacs-border bg-pacs-panel overflow-hidden">
      {/* Top PACS Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-pacs-border bg-[#0c1220] px-3 py-2">
        {/* Tools */}
        <div className="flex items-center gap-1">
          <button
            onClick={() => setToolMode("probe")}
            title="Sonde HU / Intensité"
            className={`flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition ${
              toolMode === "probe"
                ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/50"
                : "text-slate-400 hover:bg-pacs-hover hover:text-slate-200"
            }`}
          >
            <Crosshair className="h-3.5 w-3.5" />
            Sonde
          </button>
          <button
            onClick={() => setToolMode("ruler")}
            title="Mesure de distance (mm)"
            className={`flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition ${
              toolMode === "ruler"
                ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/50"
                : "text-slate-400 hover:bg-pacs-hover hover:text-slate-200"
            }`}
          >
            <Ruler className="h-3.5 w-3.5" />
            Règle
          </button>
          <button
            onClick={() => setToolMode("pan")}
            title="Déplacer l'image"
            className={`flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition ${
              toolMode === "pan"
                ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/50"
                : "text-slate-400 hover:bg-pacs-hover hover:text-slate-200"
            }`}
          >
            <Hand className="h-3.5 w-3.5" />
            Pan
          </button>

          <div className="mx-1 h-4 w-px bg-pacs-border" />

          <button
            onClick={() => setZoom((z) => Math.max(0.75, +(z - 0.25).toFixed(2)))}
            className="rounded-md p-1.5 text-slate-400 hover:bg-pacs-hover hover:text-slate-100"
            title="Dézoomer"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <span className="min-w-[40px] text-center font-mono text-[11px] text-slate-300">
            {Math.round(zoom * 100)}%
          </span>
          <button
            onClick={() => setZoom((z) => Math.min(4.0, +(z + 0.25).toFixed(2)))}
            className="rounded-md p-1.5 text-slate-400 hover:bg-pacs-hover hover:text-slate-100"
            title="Zoomer"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={() => {
              setZoom(1.0);
              setPan({ x: 0, y: 0 });
              setRuler(null);
            }}
            className="rounded-md p-1.5 text-slate-400 hover:bg-pacs-hover hover:text-slate-100"
            title="Réinitialiser vue & règle"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Overlays & Key Slice */}
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => setShowMask((v) => !v)}
            className={`flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition ${
              showMask
                ? "bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/40"
                : "text-slate-400 hover:bg-pacs-hover"
            }`}
          >
            {showMask ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            Masque IA
          </button>
          {patientCase.modality === "MR" && (
            <button
              onClick={() => setShowChronicMask((v) => !v)}
              className={`flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition ${
                showChronicMask
                  ? "bg-pink-500/20 text-pink-300 ring-1 ring-pink-500/40"
                  : "text-slate-400 hover:bg-pacs-hover"
              }`}
              title="Afficher les anciens incidents IRM (Microbleeds, Hémosidérose, Séquelles, Leucopathie)"
            >
              {showChronicMask ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              Séquelles IRM
            </button>
          )}
          <button
            onClick={() => setShowMidline((v) => !v)}
            className={`flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition ${
              showMidline
                ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40"
                : "text-slate-400 hover:bg-pacs-hover"
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            Ligne médiane
          </button>
          <button
            onClick={() => setInvertGray((v) => !v)}
            title="Inverser niveaux de gris"
            className={`rounded-md p-1.5 transition ${
              invertGray ? "bg-sky-500/20 text-sky-300" : "text-slate-400 hover:bg-pacs-hover"
            }`}
          >
            <Contrast className="h-3.5 w-3.5" />
          </button>
          {patientCase.latest_analysis && (
            <button
              onClick={() => onSliceChange(keySlice)}
              className="flex items-center gap-1 rounded-md bg-sky-500/15 px-2.5 py-1 text-xs font-medium text-sky-300 ring-1 ring-sky-500/30 hover:bg-sky-500/25"
              title="Aller à la coupe de surface hémorragique maximale"
            >
              <Target className="h-3.5 w-3.5" />
              Coupe clé #{keySlice + 1}
            </button>
          )}
        </div>
      </div>

      {/* Windowing Presets & Opacity Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-pacs-border bg-[#0a0f1c] px-3 py-1.5 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="flex items-center gap-1 text-[11px] font-medium text-slate-400">
            <Sliders className="h-3 w-3" />
            {patientCase.modality === "CT" ? "Fenêtrage HU :" : `Contraste IRM (${patientCase.mri_sequence || "MR"}) :`}
          </span>

          {patientCase.modality === "CT" ? (
            CT_PRESETS.map((p) => (
              <button
                key={p.id}
                onClick={() => {
                  setWw(p.ww);
                  setWl(p.wl);
                  setActivePreset(p.id);
                }}
                className={`rounded px-2 py-0.5 text-[11px] font-medium transition ${
                  activePreset === p.id
                    ? "bg-sky-500 text-slate-950"
                    : "bg-pacs-card text-slate-300 hover:bg-pacs-hover"
                }`}
              >
                {p.label}
              </button>
            ))
          ) : (
            <>
              {(
                [
                  ["auto", "Auto"],
                  ["high", "Contraste +"],
                  ["suscept", "Susceptibilité"],
                ] as const
              ).map(([id, lbl]) => (
                <button
                  key={id}
                  onClick={() => applyMriPreset(id)}
                  className={`rounded px-2 py-0.5 text-[11px] font-medium transition ${
                    activePreset === id
                      ? "bg-violet-500 text-white"
                      : "bg-pacs-card text-slate-300 hover:bg-pacs-hover"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </>
          )}
        </div>

        {/* Fine WW/WL & Mask Opacity */}
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-400">
          <label className="flex items-center gap-1.5">
            <MedicalTooltip term="WW" position="bottom">
              <span>WW</span>
            </MedicalTooltip>
            <input
              type="range"
              min={20}
              max={patientCase.modality === "CT" ? 3000 : 2000}
              step={10}
              value={ww}
              onChange={(e) => {
                setWw(Number(e.target.value));
                setActivePreset("custom");
              }}
              className="h-1 w-16 accent-sky-400"
            />
            <span className="w-9 font-mono text-slate-200">{Math.round(ww)}</span>
          </label>
          <label className="flex items-center gap-1.5">
            <MedicalTooltip term="WL" position="bottom">
              <span>WL</span>
            </MedicalTooltip>
            <input
              type="range"
              min={patientCase.modality === "CT" ? -200 : 0}
              max={patientCase.modality === "CT" ? 1000 : 1200}
              step={5}
              value={wl}
              onChange={(e) => {
                setWl(Number(e.target.value));
                setActivePreset("custom");
              }}
              className="h-1 w-16 accent-sky-400"
            />
            <span className="w-9 font-mono text-slate-200">{Math.round(wl)}</span>
          </label>
          {showMask && (
            <label className="flex items-center gap-1.5">
              <span>Opacité</span>
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={maskOpacity}
                onChange={(e) => setMaskOpacity(Number(e.target.value))}
                className="h-1 w-14 accent-rose-400"
              />
            </label>
          )}
        </div>
      </div>

      {/* Main Viewport Canvas + Radiological HUD */}
      <div className="relative flex flex-1 items-center justify-center bg-[#04070d] p-2 overflow-hidden min-h-[380px]">
        <canvas
          ref={canvasRef}
          onWheel={handleWheel}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={() => {
            handleMouseUp();
            setProbe(null);
          }}
          className={`max-h-full max-w-full aspect-square rounded border border-slate-800/80 shadow-2xl ${
            toolMode === "pan" ? "cursor-grab active:cursor-grabbing" : "cursor-crosshair"
          }`}
        />

        {loadingSlice && (
          <div className="pointer-events-none absolute top-11 left-1/2 -translate-x-1/2 inline-flex items-center gap-1.5 rounded-full bg-slate-950/90 px-3 py-1 text-[11px] font-medium text-sky-300 ring-1 ring-sky-500/40 shadow-lg">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            Chargement coupe #{sliceIndex + 1}...
          </div>
        )}

        {/* Radiological Orientation Markers (Axial convention: Left of image = Patient Right 'D') */}
        <span className="pointer-events-none absolute top-2 left-1/2 -translate-x-1/2 font-mono text-xs font-bold text-sky-400/80">
          A
        </span>
        <span className="pointer-events-none absolute bottom-2 left-1/2 -translate-x-1/2 font-mono text-xs font-bold text-sky-400/80">
          P
        </span>
        <span className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 font-mono text-xs font-bold text-sky-400/80">
          D
        </span>
        <span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 font-mono text-xs font-bold text-sky-400/80">
          G
        </span>

        {/* Top-Left HUD */}
        <div className="pointer-events-none absolute left-3 top-2.5 space-y-0.5 font-mono text-[11px] text-slate-300/90 drop-shadow">
          <div className="font-semibold text-sky-300">{patientCase.anonymous_code}</div>
          <div>{patientCase.series_description}</div>
          <div className="text-slate-400">
            {patientCase.patient_age_band} • Sexe {patientCase.patient_sex} • GCS {patientCase.glasgow_coma_scale}
          </div>
        </div>

        {/* Top-Right HUD */}
        <div className="pointer-events-none absolute right-3 top-2.5 space-y-0.5 text-right font-mono text-[11px] text-slate-300/90 drop-shadow">
          <div className="font-semibold text-slate-100">
            {patientCase.modality === "CT" ? "SCANNER CT" : `IRM ${patientCase.mri_sequence || "MR"}`}
          </div>
          <div className="text-slate-400">
            {patientCase.cols}×{patientCase.rows} • {patientCase.pixel_spacing_x.toFixed(2)} mm/px
          </div>
          <div className="text-slate-400">Épaisseur {patientCase.slice_thickness_mm.toFixed(1)} mm</div>
        </div>

        {/* Bottom-Left HUD */}
        <div className="pointer-events-none absolute bottom-2.5 left-3 space-y-0.5 font-mono text-[11px] text-slate-300/90 drop-shadow">
          <div>
            Coupe <span className="text-sky-300 font-semibold">{sliceIndex + 1}</span>/{patientCase.num_slices}{" "}
            {currentSlice && <span className="text-slate-400">(Z={currentSlice.meta.z_position_mm.toFixed(1)} mm)</span>}
          </div>
          <div className="text-slate-400">
            WW: {Math.round(ww)} &nbsp; WL: {Math.round(wl)}
          </div>
          {showMidline && currentSlice?.meta.midline_overlay && currentSlice.meta.midline_overlay.shift_mm >= 1.0 && (
            <div className="text-amber-300">
              MLS coupe : {currentSlice.meta.midline_overlay.shift_mm.toFixed(1)} mm
            </div>
          )}
        </div>

        {/* Bottom-Right Live Cursor Probe + Subtype Legend */}
        <div className="pointer-events-none absolute bottom-2.5 right-3 flex flex-col items-end gap-1 font-mono text-[11px]">
          {probe && (
            <div className="rounded bg-slate-950/85 px-2 py-1 text-sky-200 ring-1 ring-sky-500/30">
              X:{probe.x} Y:{probe.y} &nbsp;|&nbsp;{" "}
              <span className="font-bold text-white">
                {probe.value} {currentSlice?.meta.unit || "HU"}
              </span>
              {probe.subtype && (
                <span className="ml-1.5 rounded bg-rose-500/30 px-1 text-[10px] font-bold text-rose-200">
                  {probe.subtype}
                </span>
              )}
            </div>
          )}
          {(showMask || (patientCase.modality === "MR" && showChronicMask)) && (
            <div className="pointer-events-auto flex flex-wrap justify-end gap-1.5 rounded bg-slate-950/80 px-2 py-1 text-[10px]">
              {Object.values(SUBTYPE_COLORS)
                .filter((st) => (st.isChronic ? patientCase.modality === "MR" && showChronicMask : showMask))
                .map((st) => (
                  <MedicalTooltip key={st.code} term={st.code} align="right" position="top">
                    <span className="flex items-center gap-1 text-slate-300">
                      <span className="h-2 w-2 rounded-full" style={{ backgroundColor: st.hex }} />
                      {st.code}
                    </span>
                  </MedicalTooltip>
                ))}
            </div>
          )}
        </div>
      </div>

      {/* Bottom Scrubber & Interactive Per-Slice Hemorrhage Area Profile */}
      <div className="border-t border-pacs-border bg-[#0c1220] px-3 py-2 space-y-2">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setIsPlaying((p) => !p)}
            className="flex items-center gap-1 rounded-md bg-pacs-card px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-pacs-hover"
          >
            {isPlaying ? <Pause className="h-3.5 w-3.5 text-amber-400" /> : <Play className="h-3.5 w-3.5 text-sky-400" />}
            {isPlaying ? "Pause" : "Ciné"}
          </button>
          <input
            type="range"
            min={0}
            max={Math.max(0, patientCase.num_slices - 1)}
            value={sliceIndex}
            onChange={(e) => onSliceChange(Number(e.target.value))}
            className="h-1.5 flex-1 cursor-pointer accent-sky-400"
          />
          <span className="min-w-[64px] text-right font-mono text-xs text-slate-300">
            {sliceIndex + 1} / {patientCase.num_slices}
          </span>
        </div>

        {/* Clickable Hemorrhage Profile Across Z Slices */}
        {sliceMetrics.length > 0 && (
          <div>
            <div className="mb-1 flex items-center justify-between text-[10px] text-slate-400">
              <span>Profil de surface hémorragique par coupe (cliquez pour naviguer)</span>
              <span>
                Coupe active :{" "}
                <strong className="text-slate-200">
                  {(sliceMetrics[sliceIndex]?.hemorrhage_area_mm2 ?? 0).toFixed(0)} mm²
                </strong>
              </span>
            </div>
            <div className="flex h-9 items-end gap-[2px] rounded bg-[#070b13] p-1">
              {sliceMetrics.map((m) => {
                const pct = Math.min(100, Math.round((m.hemorrhage_area_mm2 / maxSliceArea) * 100));
                const isActive = m.slice_index === sliceIndex;
                return (
                  <button
                    key={m.slice_index}
                    type="button"
                    onClick={() => onSliceChange(m.slice_index)}
                    title={`Coupe #${m.slice_index + 1} — ${m.hemorrhage_area_mm2.toFixed(0)} mm² (${m.primary_subtype})`}
                    className={`flex-1 h-full flex items-end rounded-sm transition ${
                      isActive ? "bg-sky-500/25 ring-1 ring-sky-400" : "hover:bg-slate-800/70"
                    }`}
                  >
                    <div
                      className={`w-full rounded-t-sm transition-all ${
                        m.detected
                          ? isActive
                            ? "bg-rose-400"
                            : "bg-rose-500/75"
                          : "bg-slate-700/40"
                      }`}
                      style={{ height: `${Math.max(m.detected ? 16 : 8, pct)}%` }}
                    />
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
