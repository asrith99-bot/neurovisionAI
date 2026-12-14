import React, { useState, useEffect } from 'react';
import { X, Printer, Download, RefreshCw } from 'lucide-react';
import { API_BASE } from '../api';

export default function ReportModal({ isOpen, onClose, assessmentId, accessToken }) {
  const [htmlContent, setHtmlContent] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (isOpen && assessmentId) {
      setLoading(true);
      setError(null);
      fetch(`${API_BASE}/report/${assessmentId}?token=${accessToken || ''}`, {
        headers: accessToken ? { 'X-Assessment-Token': accessToken } : {}
      })
        .then(res => {
          if (!res.ok) throw new Error(`Could not load report (${res.status})`);
          return res.text();
        })
        .then(html => {
          setHtmlContent(html);
          setLoading(false);
        })
        .catch(err => {
          setError(err.message);
          setLoading(false);
        });
    }
  }, [isOpen, assessmentId, accessToken]);

  if (!isOpen) return null;

  const handlePrint = () => {
    const iframe = document.getElementById('report-frame');
    if (iframe && iframe.contentWindow) {
      iframe.contentWindow.focus();
      iframe.contentWindow.print();
    }
  };

  const handleDownload = () => {
    const blob = new Blob([htmlContent], { type: 'text/html' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `NeuroVision_Report_${assessmentId}.html`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/85 backdrop-blur-sm animate-fade-in">
      <div className="relative w-full max-w-5xl h-[90vh] bg-[#1d1d1f] border border-[rgba(255,255,255,0.08)] rounded-2xl  flex flex-col overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 bg-[#19191b] border-b border-[rgba(255,255,255,0.07)]">
          <div>
            <h2 className="text-base font-semibold text-[#ededed]">NeuroVision AI — Screening report</h2>
            <p className="text-xs text-[#b0b0b6] font-mono">Assessment #{assessmentId}</p>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={handleDownload}
              className="btn-secondary px-4 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
              title="Download report"
            >
              <Download className="w-4 h-4" /> Download report
            </button>
            <button
              onClick={handlePrint}
              className="btn-primary px-4 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
              title="Print Report"
            >
              <Printer className="w-4 h-4" /> Print / PDF
            </button>
            <button
              onClick={onClose}
              className="p-1.5 bg-[#252527] hover:bg-[#303034] border border-[rgba(255,255,255,0.08)] text-[#b0b0b6] hover:text-[#ededed] rounded-lg transition duration-150 ml-2 cursor-pointer"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Viewport */}
        <div className="flex-1 bg-white relative">
          {loading ? (
            <div className="absolute inset-0 flex items-center justify-center bg-[#141415] text-[#b0b0b6] gap-3">
              <RefreshCw className="w-6 h-6 animate-spin text-[#84ae92]" />
              <span className="text-sm font-medium font-mono">Loading screening report...</span>
            </div>
          ) : error ? (
            <div className="absolute inset-0 flex items-center justify-center bg-[#141415] text-rose-400 text-sm p-4 text-center">
              Failed to load report: {error}
            </div>
          ) : (
            <iframe
              id="report-frame"
              srcDoc={htmlContent}
              className="w-full h-full border-0"
              title="Screening report"
            />
          )}
        </div>
      </div>
    </div>
  );
}
