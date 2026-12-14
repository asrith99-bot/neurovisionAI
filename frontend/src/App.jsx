import React, { useState, useEffect } from 'react';
import {
  Brain, Cpu, Layers, Activity, ShieldAlert, CheckCircle2,
  RefreshCw
} from 'lucide-react';
import MriUpload from './components/MriUpload';
import CognitiveAssessment from './components/CognitiveAssessment';
import PredictionView from './components/PredictionView';
import ModelComparison from './components/ModelComparison';
import ReportModal from './components/ReportModal';
import { API_BASE } from './api';

export default function App() {
  const [activeTab, setActiveTab] = useState('screening'); // 'screening' | 'benchmarks' | 'architecture'
  const [backendStatus, setBackendStatus] = useState('checking'); // 'ok' | 'down' | 'checking'

  // Assessment state
  const [subjectId, setSubjectId] = useState('SUBJ-001');
  const [assessmentId, setAssessmentId] = useState(null);
  const [accessToken, setAccessToken] = useState(null);
  const [mriResult, setMriResult] = useState(null);
  const [cogResult, setCogResult] = useState(null);
  const [prediction, setPrediction] = useState(null);

  // Loading flags
  const [isUploadingMri, setIsUploadingMri] = useState(false);
  const [isSubmittingCog, setIsSubmittingCog] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);
  const [reportModalOpen, setReportModalOpen] = useState(false);

  // Check backend health
  useEffect(() => {
    const checkHealth = () => {
      fetch(`${API_BASE}/`)
        .then(res => res.json())
        .then(data => {
          if (data.status === 'ok') setBackendStatus('ok');
          else setBackendStatus('down');
        })
        .catch(() => setBackendStatus('down'));
    };
    checkHealth();
    const interval = setInterval(checkHealth, 8000);
    return () => clearInterval(interval);
  }, []);

  const handleMriSuccess = (data) => {
    setAssessmentId(data.assessment_id);
    setAccessToken(data.access_token);
    setMriResult(data);
  };

  const handleCogComplete = async (payload) => {
    if (!assessmentId || !accessToken) {
      alert("Please upload or load an MRI scan first before submitting cognitive tests.");
      return;
    }
    setIsSubmittingCog(true);
    try {
      const res = await fetch(`${API_BASE}/cognitive-test`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Assessment-Token": accessToken,
        },
        body: JSON.stringify({
          assessment_id: assessmentId,
          subject: subjectId,
          payload: payload,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Failed to submit cognitive features");
      }
      const data = await res.json();
      setCogResult(data);
    } catch (err) {
      console.error(err);
      alert(err.message || "Failed to submit cognitive test data.");
    } finally {
      setIsSubmittingCog(false);
    }
  };

  const handleRunFusion = async () => {
    if (!assessmentId || !accessToken) return;
    setIsPredicting(true);
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Assessment-Token": accessToken,
        },
        body: JSON.stringify({
          assessment_id: assessmentId,
          subject: subjectId,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Multimodal prediction failed");
      }
      const data = await res.json();
      setPrediction(data);
    } catch (err) {
      console.error(err);
      alert(err.message || "Prediction execution failed.");
    } finally {
      setIsPredicting(false);
    }
  };

  const handleReset = () => {
    setAssessmentId(null);
    setAccessToken(null);
    setMriResult(null);
    setCogResult(null);
    setPrediction(null);
  };

  return (
    <div className="min-h-screen bg-[#141415] text-[#ededed] flex flex-col font-sans">
      <div className="bg-[#19191b] border-b border-[rgba(255,255,255,0.07)] px-4 py-2 text-center text-xs text-[#b0b0b6] flex items-center justify-center gap-2">
        <ShieldAlert className="w-4 h-4 text-amber-300 flex-shrink-0" />
        <span>
          NeuroVision AI supports risk screening and is not a medical diagnosis. Review results with a licensed healthcare professional.
        </span>
      </div>

      {/* 2. TOP NAV HEADER */}
      <header className="bg-[#19191b] border-b border-[rgba(255,255,255,0.07)] sticky top-0 z-40">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-[#252527] border border-[rgba(255,255,255,0.09)] flex items-center justify-center">
              <Brain className="w-5 h-5 text-[#84ae92]" strokeWidth={1.6} />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-semibold text-[#ededed] text-base tracking-tight">NeuroVision AI</span>
              </div>
              <p className="text-xs text-[#b0b0b6]">MRI and cognitive risk screening</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 sm:gap-3">
            <nav aria-label="Main navigation" className="flex flex-wrap items-center bg-[#1d1d1f] p-1 rounded-lg border border-[rgba(255,255,255,0.07)] text-xs">
              <button
                onClick={() => setActiveTab('screening')}
                className={`px-4 py-1.5 rounded-lg font-medium transition duration-200 ${
                  activeTab === 'screening'
                    ? 'bg-[#252527] text-[#ededed] border border-[rgba(255,255,255,0.08)]'
                    : 'text-[#b0b0b6] hover:text-[#ededed] hover:bg-[#252527]/50'
                }`}
              >
                Screening Dashboard
              </button>
              <button
                onClick={() => setActiveTab('benchmarks')}
                className={`px-4 py-1.5 rounded-lg font-medium transition duration-200 ${
                  activeTab === 'benchmarks'
                    ? 'bg-[#252527] text-[#ededed] border border-[rgba(255,255,255,0.08)]'
                    : 'text-[#b0b0b6] hover:text-[#ededed] hover:bg-[#252527]/50'
                }`}
              >
                Model Benchmarks
              </button>
              <button
                onClick={() => setActiveTab('architecture')}
                className={`px-4 py-1.5 rounded-lg font-medium transition duration-200 ${
                  activeTab === 'architecture'
                    ? 'bg-[#252527] text-[#ededed] border border-[rgba(255,255,255,0.08)]'
                    : 'text-[#b0b0b6] hover:text-[#ededed] hover:bg-[#252527]/50'
                }`}
              >
                Architecture & methods
              </button>
            </nav>

            <div className="hidden md:flex items-center gap-2 px-3 py-2 text-xs">
              <span className={`w-2 h-2 rounded-full ${backendStatus === 'ok' ? 'bg-[#84ae92]' : backendStatus === 'down' ? 'bg-rose-400' : 'bg-amber-300'}`} />
              <span className="text-[#b0b0b6] text-xs">
                {backendStatus === 'ok' ? 'API active' : backendStatus === 'down' ? 'API unavailable' : 'Checking API'}
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* 3. MAIN WORKSPACE */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-6 sm:px-6 lg:px-8 space-y-6">
        {activeTab === 'screening' && (
          <div className="space-y-6">
            {/* Subject Info bar */}
            <div className="premium-card rounded-2xl p-4 flex flex-wrap items-center justify-between gap-4 text-xs">
              <div className="flex items-center gap-4">
                <div className="flex items-center gap-2">
                  <span className="text-[#b0b0b6] font-medium">Subject</span>
                  <input
                    type="text"
                    value={subjectId}
                    onChange={(e) => setSubjectId(e.target.value)}
                    aria-label="Subject ID"
                    className="bg-[#19191b] border border-[rgba(255,255,255,0.1)] rounded-lg px-3 py-1 text-[#ededed] font-mono focus:border-[#84ae92] focus:ring-1 focus:ring-[#84ae92]/40 outline-none transition"
                  />
                </div>
                {assessmentId && (
                  <div className="flex items-center gap-2 text-[#b0b0b6]">
                    <span>Session:</span>
                    <span className="font-mono text-[#84ae92] font-semibold">#{assessmentId}</span>
                  </div>
                )}
              </div>

              {/* Step indicator */}
              <div className="flex items-center gap-2 font-mono">
                <span className={`px-3 py-1 rounded text-[11px] font-semibold flex items-center gap-1.5 transition ${
                  mriResult ? 'bg-[#252527] text-[#84ae92] border border-[#84ae92]/30' : 'bg-[#19191b] text-[#b0b0b6] border border-[rgba(255,255,255,0.06)]'
                }`}>
                  {mriResult ? <CheckCircle2 className="w-4 h-4" /> : null} 1. MRI Scan
                </span>
                <span className="text-[#b0b0b6]/40">→</span>
                <span className={`px-3 py-1 rounded text-[11px] font-semibold flex items-center gap-1.5 transition ${
                  cogResult ? 'bg-[#252527] text-[#84ae92] border border-[#84ae92]/30' : 'bg-[#19191b] text-[#b0b0b6] border border-[rgba(255,255,255,0.06)]'
                }`}>
                  {cogResult ? <CheckCircle2 className="w-4 h-4" /> : null} 2. Cognitive
                </span>
                <span className="text-[#b0b0b6]/40">→</span>
                <span className={`px-3 py-1 rounded text-[11px] font-semibold flex items-center gap-1.5 transition ${
                  prediction ? 'bg-[#252527] text-[#84ae92] border border-[#84ae92]/30' : 'bg-[#19191b] text-[#b0b0b6] border border-[rgba(255,255,255,0.06)]'
                }`}>
                  {prediction ? <CheckCircle2 className="w-4 h-4" /> : null} 3. Joint Risk
                </span>
              </div>
            </div>

            {/* STAGE 1: MRI UPLOAD */}
            <MriUpload
              onUploadSuccess={handleMriSuccess}
              currentResult={mriResult}
              isUploading={isUploadingMri}
              setIsUploading={setIsUploadingMri}
            />

            {/* STAGE 2: COGNITIVE ASSESSMENT */}
            <CognitiveAssessment
              onComplete={handleCogComplete}
              isSubmitting={isSubmittingCog}
            />

            {/* STAGE 3: MULTIMODAL FUSION TRIGGER */}
            {mriResult && cogResult && !prediction && (
              <div className="premium-card p-6 rounded-xl flex flex-col md:flex-row items-center justify-between gap-4">
                <div className="flex items-center gap-4">
                <div className="w-12 h-12 rounded-xl bg-[#252527] border border-[rgba(255,255,255,0.08)] text-[#84ae92] flex items-center justify-center">
                    <Layers className="w-6 h-6" strokeWidth={1.6} />
                  </div>
                  <div>
                    <h3 className="text-base font-semibold text-[#ededed]">Scan and cognitive results are ready</h3>
                    <p className="text-xs text-[#b0b0b6]">
                      Combine both inputs to calculate a joint screening result.
                    </p>
                  </div>
                </div>

                <button
                  disabled={isPredicting}
                  onClick={handleRunFusion}
                  className="btn-primary px-8 py-4 text-xs font-semibold rounded-xl flex items-center gap-2 flex-shrink-0 cursor-pointer"
                >
                  {isPredicting ? (
                    <>
                      <RefreshCw className="w-4 h-4 animate-spin" />
                      Computing Multimodal Fusion...
                    </>
                  ) : (
                    <>
                      Run joint screening
                    </>
                  )}
                </button>
              </div>
            )}

            {/* STAGE 4 & 5: JOINT RESULTS & EXPLANATIONS */}
            {prediction && (
              <PredictionView
                prediction={prediction}
                assessmentId={assessmentId}
                onOpenReport={() => setReportModalOpen(true)}
                onReset={handleReset}
              />
            )}
          </div>
        )}

        {/* BENCHMARKS TAB */}
        {activeTab === 'benchmarks' && <ModelComparison />}

        {/* ARCHITECTURE TAB */}
        {activeTab === 'architecture' && (
          <div className="premium-card p-8 rounded-2xl space-y-6">
            <div className="flex items-center gap-3 pb-4 border-b border-[rgba(255,255,255,0.07)]">
              <div className="p-3 bg-[#252527] text-[#84ae92] border border-[#84ae92]/30 rounded-xl">
                <Layers className="w-6 h-6" />
              </div>
              <div>
                <h2 className="text-xl font-semibold text-[#ededed]">Architecture and methods</h2>
                <p className="text-xs text-[#b0b0b6]">How MRI and cognitive inputs contribute to a screening result</p>
              </div>
            </div>

            <div className="grid md:grid-cols-2 gap-5 text-xs text-[#b0b0b6]">
              <div className="p-5 bg-[#19191b] rounded-xl border border-[rgba(255,255,255,0.07)] space-y-2">
                <h3 className="font-semibold text-[#ededed] text-sm flex items-center gap-2">
                  <Cpu className="w-4 h-4 text-[#84ae92]" /> Vision Transformer (Stage 1)
                </h3>
                <p className="leading-relaxed">
                  Encodes axial slices or 3D NIfTI volumes as spatial patches, then projects them through multi-head self-attention into a 64-dimensional representation.
                </p>
                <div className="font-mono text-[11px] text-[#a3c0aa] pt-2">
                  Output: 64-d MRI Embedding (not early hard label)
                </div>
              </div>

              <div className="p-5 bg-[#19191b] rounded-xl border border-[rgba(255,255,255,0.07)] space-y-2">
                <h3 className="font-semibold text-[#ededed] text-sm flex items-center gap-2">
                  <Brain className="w-4 h-4 text-[#84ae92]" /> Cognitive Feature Encoder (Stage 2)
                </h3>
                <p className="leading-relaxed">
                  Ingests standardized computerized battery results (Memory accuracy, false alarms, attention continuous performance hit-rate, reaction time mean & jitter, narrative delayed recall).
                </p>
                <div className="font-mono text-[11px] text-[#a3c0aa] pt-2">
                  Output: 10-d standardized feature vector → 64-d projection
                </div>
              </div>

              <div className="p-5 bg-[#19191b] rounded-xl border border-[rgba(255,255,255,0.07)] space-y-2">
                <h3 className="font-semibold text-[#ededed] text-sm flex items-center gap-2">
                  <Layers className="w-4 h-4 text-[#84ae92]" /> Multimodal Transformer Fusion (Stage 3)
                </h3>
                <p className="leading-relaxed">
                  The multimodal transformer combines both representations and returns probabilities for low, moderate, and high risk categories.
                </p>
                <div className="font-mono text-[11px] text-[#a3c0aa] pt-2">
                  Output: P(LOW), P(MODERATE), P(HIGH) + Margin
                </div>
              </div>

              <div className="p-5 bg-[#19191b] rounded-xl border border-[rgba(255,255,255,0.07)] space-y-2">
                <h3 className="font-semibold text-[#ededed] text-sm flex items-center gap-2">
                  <Activity className="w-4 h-4 text-[#84ae92]" /> Model-Faithful Explainability (Stage 4)
                </h3>
                <p className="leading-relaxed">
                  Patch occlusion sensitivity on the MRI scan is combined with feature ablation on the cognitive encoder to show which inputs influenced the result.
                </p>
                <div className="font-mono text-[11px] text-[#a3c0aa] pt-2">
                  Output: Modality balance % + Spatial coordinates + Indicator impact
                </div>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* 4. FOOTER */}
      <footer className="bg-[#19191b] border-t border-[rgba(255,255,255,0.07)] py-4 px-6 mt-12 text-xs text-[#b0b0b6]">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>NeuroVision AI · Alzheimer’s risk screening</span>
          <span className="text-[11px] font-mono">
            API: <a href={`${API_BASE}/docs`} target="_blank" rel="noreferrer" className="text-[#a3c0aa] hover:underline">/docs</a> ·
            Cognitive prototype: <a href="/cognitive/" target="_blank" rel="noreferrer" className="text-[#a3c0aa] hover:underline">/cognitive/</a>
          </span>
        </div>
      </footer>

      {/* 5. PRINTABLE REPORT MODAL */}
      <ReportModal
        isOpen={reportModalOpen}
        onClose={() => setReportModalOpen(false)}
        assessmentId={assessmentId}
        accessToken={accessToken}
      />
    </div>
  );
}
