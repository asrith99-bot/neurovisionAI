
import React, { useState } from 'react';
import {
  UploadCloud, Cpu, RefreshCw, Eye, CheckCircle2,
  Scan, AlertTriangle
} from 'lucide-react';
import { API_BASE } from '../api';

const clientValidateImage = (file) => {
  return new Promise((resolve) => {
    // Only pre-validate standard web image types; NIfTI is validated on backend
    if (!file.type.startsWith('image/')) {
      resolve({ valid: true });
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => {
      const img = new Image();
      img.onload = () => {
        const w = img.width;
        const h = img.height;
        if (w < 32 || h < 32) {
          resolve({
            valid: false,
            reason: `Resolution too low (${w}×${h}px). Minimum required resolution is 32×32.`
          });
          return;
        }

        const aspect = Math.max(w, h) / Math.min(w, h);
        if (aspect > 2.5) {
          resolve({
            valid: false,
            reason: `Extreme aspect ratio (${aspect.toFixed(2)} > 2.50). Brain MRI scans are typically centered in a standard field of view.`
          });
          return;
        }

        const canvas = document.createElement('canvas');
        canvas.width = 64;
        canvas.height = 64;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0, 64, 64);
        const data = ctx.getImageData(0, 0, 64, 64).data;

        let totalChroma = 0;
        let highChromaPixels = 0;
        let whitePixels = 0;
        const numPixels = 64 * 64;

        for (let i = 0; i < data.length; i += 4) {
          const r = data[i];
          const g = data[i + 1];
          const b = data[i + 2];
          const chroma = (Math.abs(r - g) + Math.abs(r - b) + Math.abs(g - b)) / 3.0;
          totalChroma += chroma;
          if (chroma > 25) highChromaPixels++;
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          if (lum > 220) whitePixels++;
        }

        const meanChroma = totalChroma / numPixels;
        const highChromaRatio = highChromaPixels / numPixels;

        if (meanChroma > 16.0 || highChromaRatio > 0.18) {
          resolve({
            valid: false,
            reason: `Color detected (chroma index: ${meanChroma.toFixed(1)}). Clinical brain MRI scans are monochrome grayscale acquisitions. Uploaded file appears to be a natural photo, illustration, or non-medical graphic.`
          });
          return;
        }

        if (whitePixels / numPixels > 0.90) {
          resolve({
            valid: false,
            reason: `Document or solid white background detected. MRI scans require dark scanner air background.`
          });
          return;
        }

        resolve({ valid: true });
      };
      img.onerror = () => resolve({ valid: true }); // fallback to backend
      img.src = e.target.result;
    };
    reader.onerror = () => resolve({ valid: true });
    reader.readAsDataURL(file);
  });
};

export default function MriUpload({ onUploadSuccess, currentResult, isUploading, setIsUploading }) {
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState(null);
  const [sampleLoading, setSampleLoading] = useState(false);
  const [showGrid, setShowGrid] = useState(true);
  const [colormap, setColormap] = useState('mono'); // 'emerald' | 'mono' | 'contrast'
  const [hoveredCell, setHoveredCell] = useState(null);

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") setDragActive(true);
    else if (e.type === "dragleave") setDragActive(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  };

  const handleChange = (e) => {
    e.preventDefault();
    if (e.target.files && e.target.files[0]) {
      handleFileUpload(e.target.files[0]);
    }
  };

  const handleFileUpload = async (file) => {
    setError(null);

    // Instant client-side validation for image files
    const validation = await clientValidateImage(file);
    if (!validation.valid) {
      setError(validation.reason);
      return;
    }

    setIsUploading(true);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_BASE}/upload-mri`, {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || `Server returned ${res.status}`);
      }

      const data = await res.json();
      onUploadSuccess(data);
    } catch (err) {
      console.error(err);
      setError(err.message || "Failed to process MRI scan");
    } finally {
      setIsUploading(false);
    }
  };

  const handleLoadSample = async () => {
    setError(null);
    setSampleLoading(true);
    try {
      const res = await fetch(`${API_BASE}/sample-mri`);
      if (!res.ok) throw new Error("Could not load sample MRI scan");
      const blob = await res.blob();
      const file = new File([blob], "sample_mri.png", { type: "image/png" });
      await handleFileUpload(file);
    } catch (err) {
      setError(err.message);
    } finally {
      setSampleLoading(false);
    }
  };

  const GRID_CELLS = Array.from({ length: 16 }, (_, i) => ({
    id: i,
    row: Math.floor(i / 4),
    col: i % 4
  }));

  return (
    <div className="premium-card rounded-2xl p-6 relative overflow-hidden">
      {/* Top Header */}
      <div className="flex flex-wrap items-center justify-between pb-4 border-b border-[rgba(255,255,255,0.07)] mb-6 gap-3">
        <div className="flex items-center gap-3">
          <div className="p-3 bg-[#252527] text-[#84ae92] rounded-xl border border-[#84ae92]/25 ">
            <Cpu className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-xl font-semibold tracking-tight text-[#ededed] flex items-center gap-2">
                MRI scan
              </h2>
              <span className="px-2 py-0.5 text-[10px] font-mono bg-[#252527] text-[#a3c0aa] rounded border border-[#84ae92]/25">
                80 × 80 axial
              </span>
            </div>
            <p className="text-xs text-[#b0b0b6]">
              Upload an axial image or a 3D NIfTI volume for screening
            </p>
          </div>
        </div>


        <button
          onClick={handleLoadSample}
          disabled={isUploading || sampleLoading}
          className="btn-secondary px-4 py-1.5 text-xs font-semibold rounded-lg flex items-center gap-2 cursor-pointer"
        >
          {sampleLoading ? <RefreshCw className="w-4 h-4 animate-spin text-[#84ae92]" /> : <Eye className="w-4 h-4 text-[#84ae92]" />}
          Load sample scan
        </button>
      </div>

      {error && (
        <div className="mb-6 p-4 bg-[#14080A] border border-rose-500/50 rounded-2xl text-rose-200 text-xs  flex flex-col sm:flex-row sm:items-center justify-between gap-3 animate-fade-in">
          <div className="flex items-start gap-3">
            <div className="p-2 bg-rose-500/20 text-rose-400 rounded-xl border border-rose-500/30 flex-shrink-0 mt-0.5">
              <AlertTriangle className="w-5 h-5" />
            </div>
            <div>
              <div className="font-semibold text-rose-100 flex items-center gap-2 text-sm">
                Scan could not be processed
              </div>
              <p className="text-rose-200/90 mt-1 leading-relaxed max-w-xl font-mono text-[11px]">
                {error}
              </p>
              <p className="mt-2 text-xs text-rose-200/80">Accepted: grayscale images, axial slices, or NIfTI volumes</p>
            </div>
          </div>
          <button
            onClick={handleLoadSample}
            disabled={sampleLoading}
            className="self-start sm:self-center px-4 py-2 bg-rose-500/20 hover:bg-rose-500/30 text-rose-200 border border-rose-500/40 rounded-xl font-semibold text-xs transition duration-150 flex items-center gap-2 flex-shrink-0 cursor-pointer"
          >
            <Eye className="w-4 h-4 text-rose-300" />
            Load sample scan
          </button>
        </div>
      )}

      {!currentResult ? (
        <div
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
          className={`border-2 border-dashed rounded-xl p-10 text-center transition duration-200 relative overflow-hidden ${
            dragActive
              ? 'border-[#84ae92] bg-[#84ae92]/5 '
              : 'border-[rgba(255,255,255,0.08)] hover:border-[#84ae92]/40 bg-[#19191b]'
          }`}
        >
          <input
            type="file"
            id="mri-file-input"
            className="hidden"
            accept=".png,.jpg,.jpeg,.nii,.nii.gz"
            onChange={handleChange}
            disabled={isUploading}
          />
          <div className="w-14 h-14 bg-[#252527] border border-[rgba(255,255,255,0.08)] text-[#84ae92] rounded-2xl flex items-center justify-center mx-auto mb-4 ">
            <UploadCloud className="w-7 h-7" />
          </div>
          <h3 className="text-base font-semibold text-[#ededed] mb-1">
            {isUploading ? "Uploading & Preprocessing Slice..." : "Upload Brain MRI Scan"}
          </h3>
          <p className="text-xs text-[#b0b0b6] mb-5">
            Supports 2D slices (PNG, JPG) or 3D NIfTI volumes (.nii, .nii.gz)
          </p>
          <label
            htmlFor="mri-file-input"
            className="btn-primary inline-flex items-center gap-2 px-6 py-2.5 text-xs rounded-xl cursor-pointer"
          >
            <Scan className="w-4 h-4" />
            {isUploading ? "Processing..." : "Select File"}
          </label>
        </div>
      ) : (
        <div className="grid lg:grid-cols-12 gap-6 items-center">
          {/* HIGH-TECH MRI VIEWER (5 COLS) */}
          <div className="lg:col-span-5 flex flex-col items-center">
            <div className="relative p-3 bg-[#141415] rounded-xl border border-[rgba(255,255,255,0.08)] group">
              {/* Subtle emerald laser scan beam */}

              {/* Minimal corner brackets */}
              <div className="absolute top-1.5 left-1.5 w-2.5 h-2.5 border-t border-l border-[#84ae92]/60" />
              <div className="absolute top-1.5 right-1.5 w-2.5 h-2.5 border-t border-r border-[#84ae92]/60" />
              <div className="absolute bottom-1.5 left-1.5 w-2.5 h-2.5 border-b border-l border-[#84ae92]/60" />
              <div className="absolute bottom-1.5 right-1.5 w-2.5 h-2.5 border-b border-r border-[#84ae92]/60" />

              {/* Slice Display */}
              <div className="relative w-52 h-52 rounded-xl overflow-hidden bg-black">
                <img
                  src={`${API_BASE}/slice/${currentResult.assessment_id}`}
                  alt="Preprocessed Axial MRI"
                  className={`w-full h-full object-cover transition-[filter] duration-200 ${
                    colormap === 'emerald' ? 'filter contrast-125 brightness-105 hue-rotate-[90deg] saturate-150' :
                    colormap === 'contrast' ? 'filter contrast-150 brightness-110' :
                    'filter grayscale contrast-125'
                  }`}
                  onError={(e) => {
                    e.target.onerror = null;
                    e.target.src = "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' width='100' height='100' fill='%23080D0A'><rect width='100' height='100'/></svg>";
                  }}
                />

                {/* 4x4 Spatial Patch Grid */}
                {showGrid && (
                  <div className="absolute inset-0 grid grid-cols-4 grid-rows-4 pointer-events-auto">
                    {GRID_CELLS.map((cell) => (
                      <div
                        key={cell.id}
                        onMouseEnter={() => setHoveredCell(cell)}
                        onMouseLeave={() => setHoveredCell(null)}
                        className={`border border-[rgba(132,174,146,0.18)] transition-colors duration-150 cursor-crosshair flex items-center justify-center ${
                          hoveredCell?.id === cell.id
                            ? 'bg-[#84ae92]/25 '
                            : 'hover:bg-[#84ae92]/10'
                        }`}
                      >
                        <span className="text-[9px] font-mono text-[#a3c0aa]/70 select-none">
                          {cell.row},{cell.col}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* HUD readout */}
              <div className="mt-2 px-2 py-1 bg-[#19191b] rounded-lg border border-[rgba(255,255,255,0.06)] flex items-center justify-between text-[11px] font-mono text-[#a3c0aa]">
                <span>FOV: 80 × 80 px</span>
                <span>Plane: axial</span>
                <span>Slice: center</span>
              </div>
            </div>

            {/* View controls */}
            <div className="flex items-center gap-2 mt-3">
              <button
                onClick={() => setShowGrid(!showGrid)}
                className={`px-3 py-1 text-[11px] rounded-lg border font-mono transition duration-150 ${
                  showGrid ? 'bg-[#252527] border-[#84ae92]/40 text-[#84ae92]' : 'bg-[#19191b] border-[rgba(255,255,255,0.08)] text-[#b0b0b6]'
                }`}
              >
                {showGrid ? 'Grid: on' : 'Grid: off'}
              </button>
              <button
                onClick={() => setColormap(colormap === 'mono' ? 'contrast' : colormap === 'contrast' ? 'emerald' : 'mono')}
                className="px-3 py-1 text-[11px] rounded-lg border border-[rgba(255,255,255,0.08)] bg-[#19191b] text-[#b0b0b6] hover:text-[#ededed] font-mono hover:border-[#84ae92]/40 transition duration-150"
              >
                Tone: {colormap === 'mono' ? 'grayscale' : colormap}
              </button>
            </div>
          </div>

          {/* PROBABILITY METERS (7 COLS) */}
          <div className="lg:col-span-7 space-y-4">
            <div className="flex items-center justify-between p-4 bg-[#19191b] rounded-xl border border-[rgba(255,255,255,0.07)]">
              <div>
                <span className="text-xs font-mono  text-[#b0b0b6]">MRI risk estimate</span>
                <div className="text-lg font-semibold text-[#ededed] flex items-center gap-2 mt-0.5">
                  <span className="w-2 h-2 rounded-full bg-[#84ae92]" />
                  {currentResult.mri_risk.HIGH > 0.5 ? 'High risk' :
                   currentResult.mri_risk.MODERATE > 0.5 ? 'Moderate risk' : 'Low risk'}
                </div>
              </div>
              <div className="text-right font-mono">
                <span className="text-[11px] text-[#b0b0b6]">Top class probability</span>
                <div className="text-xl font-semibold text-[#84ae92]">
                  {Math.round(Math.max(...Object.values(currentResult.mri_probs4)) * 100)}%
                </div>
              </div>
            </div>

            {/* 4-Class Breakdown */}
            <div className="space-y-3 bg-[#19191b] p-4 rounded-xl border border-[rgba(255,255,255,0.07)]">
              <span className="text-[11px] font-mono  text-[#b0b0b6] block mb-1">
                MRI class probabilities
              </span>
              {Object.entries(currentResult.mri_probs4).map(([cls, prob]) => {
                const pct = Math.round(prob * 100);
                return (
                  <div key={cls} className="space-y-1">
                    <div className="flex justify-between text-xs font-mono">
                      <span className="text-[#ededed] capitalize">{cls.replace(/_/g, ' ')}</span>
                      <span className="text-[#84ae92] font-semibold">{pct}%</span>
                    </div>
                    <div className="h-2 w-full bg-[#252527] rounded-full overflow-hidden p-0.5 border border-[rgba(255,255,255,0.05)]">
                      <div
                        className="h-full rounded-full bg-[#84ae92]"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Status footer */}
            <div className="flex items-center justify-between text-xs pt-1 border-t border-[rgba(255,255,255,0.07)]">
              <span className="flex items-center gap-1.5 text-[#84ae92] font-mono text-[11px]">
                <CheckCircle2 className="w-4 h-4" /> MRI representation ready
              </span>
              <label
                htmlFor="mri-file-input"
                className="text-[#84ae92] hover:underline cursor-pointer font-mono text-[11px]"
              >
                Upload a different scan
              </label>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
