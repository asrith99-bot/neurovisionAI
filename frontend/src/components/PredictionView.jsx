import React from 'react';
import { ShieldAlert, ShieldCheck, AlertTriangle, FileText, Download, RotateCcw, Activity, Compass } from 'lucide-react';

export default function PredictionView({ prediction, assessmentId, onOpenReport, onReset }) {
  if (!prediction) return null;

  const { risk, confidence, probabilities, modality, mri_top_regions, cog_top_indicators } = prediction;

  const isHigh = risk === 'HIGH';
  const isMod = risk === 'MODERATE';
  const riskLabel = isHigh ? 'High risk' : isMod ? 'Moderate risk' : 'Low risk';

  const mriPct = Math.round((modality?.mri ?? 0.5) * 100);
  const cogPct = 100 - mriPct;

  const confPct = Math.round((confidence ?? 1.0) * 100);

  const downloadJson = () => {
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(prediction, null, 2));
    const dlAnchorElem = document.createElement('a');
    dlAnchorElem.setAttribute("href", dataStr);
    dlAnchorElem.setAttribute("download", `neurovision_assessment_${assessmentId}.json`);
    dlAnchorElem.click();
  };

  return (
    <div className="space-y-6">
      {/* MAIN RISK CARD */}
      <div className={`p-8 rounded-2xl relative overflow-hidden transition duration-200 ${
        isHigh
          ? 'bg-[#1d1d1f] border border-rose-500/40 '
          : isMod
          ? 'bg-[#1d1d1f] border border-amber-500/40 '
          : 'bg-[#1d1d1f] border border-[#84ae92]/35 '
      }`}>
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div className="flex items-center gap-5">
            <div className={`w-16 h-16 rounded-2xl flex items-center justify-center  ${
              isHigh ? 'bg-rose-500/15 text-rose-400 border border-rose-500/30' :
              isMod ? 'bg-amber-500/15 text-amber-400 border border-amber-500/30' :
              'bg-[#252527] text-[#84ae92] border border-[#84ae92]/35 '
            }`}>
              {isHigh ? <ShieldAlert className="w-8 h-8" /> :
               isMod ? <AlertTriangle className="w-8 h-8" /> :
               <ShieldCheck className="w-8 h-8" />}
            </div>
            <div>
              <div className="flex items-center gap-2 mb-1">
                <span className="text-xs  font-mono text-[#b0b0b6]">
                   Joint screening estimate
                </span>
                <span className="text-xs font-mono text-[#84ae92]">#{assessmentId}</span>
              </div>
              <h1 className="text-3xl md:text-4xl font-semibold tracking-tight text-[#ededed]">
                {riskLabel}
              </h1>
              <p className="text-xs text-[#b0b0b6] mt-1 max-w-lg leading-relaxed">
                Review this screening estimate with a licensed healthcare professional.
              </p>
            </div>
          </div>

          <div className="flex flex-col items-end gap-1.5 text-right font-mono">
              <div className="text-xs text-[#b0b0b6]">Model confidence</div>
            <div className="text-3xl font-semibold text-[#ededed]">{confPct}%</div>
            <span className="text-[11px] text-[#b0b0b6]">
              Margin: {typeof prediction.margin === 'number' ? (prediction.margin * 100).toFixed(1) + '%' : 'N/A'}
            </span>
          </div>
        </div>

        {/* PROBABILITY DISTRIBUTION */}
        <div className="mt-8 pt-6 border-t border-[rgba(255,255,255,0.07)]">
          <div className="text-xs font-semibold text-[#b0b0b6] font-mono  mb-3">
            Risk probabilities
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            {[
              { label: 'Low risk', val: probabilities?.LOW ?? 0, color: 'emerald' },
              { label: 'Moderate risk', val: probabilities?.MODERATE ?? 0, color: 'amber' },
              { label: 'High risk', val: probabilities?.HIGH ?? 0, color: 'rose' }
            ].map((item) => {
              const p = Math.round(item.val * 100);
              return (
                <div key={item.label} className="p-3 bg-[#19191b] rounded-xl border border-[rgba(255,255,255,0.06)]">
                  <div className="flex justify-between text-xs mb-1.5 font-mono">
                    <span className="text-[#b0b0b6] font-medium">{item.label}</span>
                    <span className="text-[#ededed] font-semibold">{p}%</span>
                  </div>
                    <div className="h-2 w-full bg-[#252527] rounded-full overflow-hidden border border-[rgba(255,255,255,0.04)]">
                    <div
                       className={`h-full rounded-full ${
                        item.color === 'emerald' ? 'bg-[#84ae92]' :
                        item.color === 'amber' ? 'bg-amber-400' : 'bg-rose-500'
                      }`}
                      style={{ width: `${p}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* MODALITY CONTRIBUTION */}
        <div className="mt-6 pt-6 border-t border-[rgba(255,255,255,0.07)]">
          <div className="flex justify-between text-xs font-mono  mb-2">
            <span className="text-[#b0b0b6]">Input contribution</span>
            <span className="text-[#a3c0aa]">MRI {mriPct}% · Cog {cogPct}%</span>
          </div>
          <div className="h-2.5 w-full bg-[#252527] rounded-full overflow-hidden flex border border-[rgba(255,255,255,0.05)]">
            <div
              className="h-full bg-[#84ae92]"
              style={{ width: `${mriPct}%` }}
              title={`MRI Contribution: ${mriPct}%`}
            />
            <div
              className="h-full bg-[#a3c0aa]"
              style={{ width: `${cogPct}%` }}
              title={`Cognitive Contribution: ${cogPct}%`}
            />
          </div>
        </div>
      </div>

      {/* EXPLAINABILITY GRID */}
      <div className="grid md:grid-cols-2 gap-6">
        {/* Top MRI regions */}
          <div className="premium-card p-6 rounded-xl">
          <div className="flex items-center gap-3 mb-4 text-[#84ae92]">
            <Compass className="w-5 h-5" />
            <h3 className="font-semibold text-[#ededed] text-base">MRI regions with the largest effect</h3>
          </div>
          <p className="text-xs text-[#b0b0b6] mb-4">
            Patch occlusion sensitivity computed on 4x4 spatial axial grid:
          </p>
          <div className="space-y-2">
            {mri_top_regions && mri_top_regions.length > 0 ? (
              mri_top_regions.map((reg, idx) => (
                <div key={idx} className="p-3 bg-[#19191b] rounded-xl border border-[rgba(255,255,255,0.06)] flex items-center justify-between text-xs">
                  <div className="flex items-center gap-2">
                    <span className="w-5 h-5 rounded-full bg-[#252527] border border-[rgba(255,255,255,0.08)] font-mono text-[10px] text-[#b0b0b6] flex items-center justify-center">
                      #{idx + 1}
                    </span>
                    <span className="text-[#ededed] font-medium capitalize">
                      {reg.region.replace(/-/g, ' ')}
                    </span>
                  </div>
                  <span className="font-mono text-[#84ae92] font-semibold">
                    {(reg.importance * 100).toFixed(1)}% drop
                  </span>
                </div>
              ))
            ) : (
              <div className="text-xs text-[#b0b0b6] italic">No region weights available.</div>
            )}
          </div>
        </div>

        {/* Top Cognitive indicators */}
          <div className="premium-card p-6 rounded-xl">
          <div className="flex items-center gap-3 mb-4 text-[#a3c0aa]">
            <Activity className="w-5 h-5" />
            <h3 className="font-semibold text-[#ededed] text-base">Cognitive features with the largest effect</h3>
          </div>
          <p className="text-xs text-[#b0b0b6] mb-4">
            Drop-one feature ablation ranking from multimodal posterior head:
          </p>
          <div className="space-y-2">
            {cog_top_indicators && cog_top_indicators.length > 0 ? (
              cog_top_indicators.map((ind, idx) => (
                <div key={idx} className="p-3 bg-[#19191b] rounded-xl border border-[rgba(255,255,255,0.06)] flex items-center justify-between text-xs">
                  <div className="flex items-center gap-2">
                    <span className="w-5 h-5 rounded-full bg-[#252527] border border-[rgba(255,255,255,0.08)] font-mono text-[10px] text-[#b0b0b6] flex items-center justify-center">
                      #{idx + 1}
                    </span>
                    <span className="text-[#ededed] font-mono font-medium">
                      {ind.input}
                    </span>
                  </div>
                  <span className="font-mono text-[#a3c0aa] font-semibold">
                    {(ind.drop * 100).toFixed(1)}% influence
                  </span>
                </div>
              ))
            ) : (
              <div className="text-xs text-[#b0b0b6] italic">No feature ranking available.</div>
            )}
          </div>
        </div>
      </div>

      {/* CLINICAL RECOMMENDATIONS & DISCLAIMER */}
      <div className="premium-card p-6 rounded-xl">
        <h3 className="font-semibold text-[#ededed] text-base mb-2">Suggested next steps</h3>
        <ul className="text-xs text-[#b0b0b6] space-y-2 list-disc list-inside mb-4 leading-relaxed">
          {isHigh ? (
            <>
              <li>Schedule comprehensive clinical neurological evaluation including formal MMSE and MoCA scoring.</li>
              <li>Provide this explainable screening summary and raw scan to your primary care physician or neurologist.</li>
              <li>Evaluate reversible cognitive causes (B12 deficiency, thyroid dysregulation, sleep apnea).</li>
            </>
          ) : isMod ? (
            <>
              <li>Schedule a follow-up cognitive evaluation in 6 months to monitor any longitudinal trajectory.</li>
              <li>Maintain cardiovascular activity, aerobic exercise (150 min/wk), and Mediterranean-style nutrition.</li>
              <li>Engage in targeted cognitive stimulation and structured sleep hygiene.</li>
            </>
          ) : (
            <>
              <li>Maintain routine annual wellness checks and proactive cognitive health lifestyle.</li>
              <li>Support optimal sleep duration (7–8 hours) and stress-reduction protocols.</li>
              <li>Screening baseline recorded successfully for future longitudinal comparison.</li>
            </>
          )}
        </ul>

        <div className="p-3 bg-[#19191b] border border-amber-500/30 rounded-xl text-amber-100 text-xs">
          <strong className="text-amber-200">Screening disclaimer:</strong> NeuroVision AI is an exploratory risk-screening tool, not a medical diagnosis. A diagnosis requires clinical evaluation.
        </div>
      </div>

      {/* ACTIONS */}
      <div className="flex flex-wrap items-center justify-between gap-4 pt-2">
        <button
          onClick={onReset}
          className="btn-secondary px-4 py-2 text-xs font-semibold rounded-xl flex items-center gap-2 cursor-pointer"
        >
          <RotateCcw className="w-4 h-4" /> Start new assessment
        </button>

        <div className="flex gap-3">
          <button
            onClick={downloadJson}
            className="btn-secondary px-4 py-2 text-xs font-semibold rounded-xl flex items-center gap-2 cursor-pointer"
          >
            <Download className="w-4 h-4" /> Export data (JSON)
          </button>
          <button
            onClick={onOpenReport}
            className="btn-primary px-6 py-2.5 text-xs font-semibold rounded-xl flex items-center gap-2 cursor-pointer"
          >
          <FileText className="w-4 h-4" /> Open screening report
          </button>
        </div>
      </div>
    </div>
  );
}
