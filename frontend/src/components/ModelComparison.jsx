import React, { useState, useEffect } from 'react';
import { Layers, Cpu } from 'lucide-react';
import { API_BASE } from '../api';

const FALLBACK_MRI_MODELS = [
  { name: "BigCNN", acc: "0.583", f1: "0.620", auc: "0.821", riskF1: "0.531", mildVsMod: "0.989", badge: "Selected" },
  { name: "BigViT (Vision Transformer)", acc: "0.527", f1: "0.366", auc: "0.765", riskF1: "0.504", mildVsMod: "0.920", badge: "ViT Prototype" }
];

const FALLBACK_FUSION_MODELS = [
  { name: "Multimodal Fusion (Concat)", acc: "0.911", f1: "0.913", auc: "0.985", desc: "Late fusion combining MRI posteriors with 10-d cognitive vectors" },
  { name: "Cognitive-Only Baseline", acc: "0.889", f1: "0.889", auc: "0.958", desc: "Neuropsychological feature encoder alone" },
  { name: "MRI-Only Baseline", acc: "0.594", f1: "0.594", auc: "0.803", desc: "Isolated single-slice neuroimaging classifier" }
];

const fmt3 = (v, fallback) => (typeof v === 'number' ? v.toFixed(3) : fallback);

export default function ModelComparison() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE}/model-comparison`)
      .then(res => (res.ok ? res.json() : null))
      .then(d => {
        if (active && d) setData(d);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => { active = false; };
  }, []);

  const mriRaw = data?.mri_models?.models;
  const mriModels = mriRaw
    ? [
        {
          name: "BigCNN",
          acc: fmt3(mriRaw.best_cnn?.slice_4class?.acc, "0.583"),
          f1: fmt3(mriRaw.best_cnn?.slice_4class?.f1_macro, "0.620"),
          auc: fmt3(mriRaw.best_cnn?.slice_4class?.auc, "0.821"),
          riskF1: fmt3(mriRaw.best_cnn?.slice_risk_3class?.f1_macro, "0.531"),
          mildVsMod: fmt3(mriRaw.best_cnn?.mild_vs_moderate?.acc, "0.989"),
          badge: "Selected",
        },
        {
          name: "BigViT (Vision Transformer)",
          acc: fmt3(mriRaw.best_vit?.slice_4class?.acc, "0.527"),
          f1: fmt3(mriRaw.best_vit?.slice_4class?.f1_macro, "0.366"),
          auc: fmt3(mriRaw.best_vit?.slice_4class?.auc, "0.765"),
          riskF1: fmt3(mriRaw.best_vit?.slice_risk_3class?.f1_macro, "0.504"),
          mildVsMod: fmt3(mriRaw.best_vit?.mild_vs_moderate?.acc, "0.920"),
          badge: "ViT Prototype",
        },
      ]
    : FALLBACK_MRI_MODELS;

  const fusRaw = data?.fusion_models?.models;
  const fusionModels = fusRaw
    ? [
        {
          name: "Multimodal Fusion (Concat)",
          acc: fmt3(fusRaw.concat?.acc, "0.911"),
          f1: fmt3(fusRaw.concat?.f1, "0.913"),
          auc: fmt3(fusRaw.concat?.auc, "0.985"),
          desc: "Late fusion combining MRI posteriors with 10-d cognitive vectors",
        },
        {
          name: "Cognitive-Only Baseline",
          acc: fmt3(fusRaw.cog_only?.acc, "0.889"),
          f1: fmt3(fusRaw.cog_only?.f1, "0.889"),
          auc: fmt3(fusRaw.cog_only?.auc, "0.958"),
          desc: "Neuropsychological feature encoder alone",
        },
        {
          name: "MRI-Only Baseline",
          acc: fmt3(fusRaw.mri_only?.acc, "0.594"),
          f1: fmt3(fusRaw.mri_only?.f1, "0.594"),
          auc: fmt3(fusRaw.mri_only?.auc, "0.803"),
          desc: "Isolated single-slice neuroimaging classifier",
        },
      ]
    : FALLBACK_FUSION_MODELS;

  return (
    <div className="space-y-6">
      <div className="premium-card p-6 rounded-2xl">
        <div className="flex items-center gap-3 mb-3">
          <div className="p-3 bg-[#252527] text-[#84ae92] rounded-xl border border-[rgba(255,255,255,0.08)]">
            <Layers className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-xl font-semibold text-[#ededed]">Model comparison</h2>
            <p className="text-xs text-[#b0b0b6]">Reported scores for MRI models and combined MRI and cognitive inputs</p>
          </div>
        </div>

        <p className="text-xs text-[#b0b0b6] leading-relaxed mb-6">
          {loading
            ? "Loading comparison metrics from backend..."
            : data?.mri_models?.dataset
              ? `${data.mri_models.dataset} — live benchmark metrics from backend evaluation artifacts.`
              : "Scores shown here are the values recorded in the project comparison table."}
        </p>

        {/* MRI BENCHMARK TABLE */}
        <div className="mb-6">
          <h3 className="text-xs font-semibold font-mono  text-[#b0b0b6] mb-3 flex items-center gap-2">
            <Cpu className="w-4 h-4 text-[#84ae92]" /> MRI model scores
          </h3>
          <div className="overflow-x-auto rounded-xl border border-[rgba(255,255,255,0.07)]">
            <table className="w-full text-left text-xs text-[#b0b0b6]">
              <thead className="bg-[#19191b] text-[#b0b0b6] font-mono text-[11px] border-b border-[rgba(255,255,255,0.07)]">
                <tr>
                  <th className="py-3 px-4">Architecture</th>
                  <th className="py-3 px-4">Accuracy</th>
                  <th className="py-3 px-4">Macro F1</th>
                  <th className="py-3 px-4">ROC-AUC</th>
                  <th className="py-3 px-4">Risk F1</th>
                  <th className="py-3 px-4">Mild vs moderate</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[rgba(255,255,255,0.05)] font-mono">
                {mriModels.map((m, idx) => (
                  <tr key={idx} className={m.badge.includes("Winner") ? "bg-[#252527]/40" : ""}>
                    <td className="py-3 px-4 font-sans font-medium text-[#ededed] flex items-center gap-2">
                      {m.name}
                      {m.badge === "Selected" && (
                        <span className="px-2 py-0.5 bg-[#252527] text-[#a3c0aa] border border-[rgba(255,255,255,0.1)] text-[10px] rounded">Selected</span>
                      )}
                    </td>
                    <td className="py-3 px-4">{m.acc}</td>
                    <td className="py-3 px-4 text-[#84ae92] font-semibold">{m.f1}</td>
                    <td className="py-3 px-4">{m.auc}</td>
                    <td className="py-3 px-4">{m.riskF1}</td>
                    <td className="py-3 px-4 text-[#a3c0aa]">{m.mildVsMod}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* MULTIMODAL FUSION ADVANTAGE */}
        <div>
          <h3 className="text-xs font-semibold font-mono  text-[#b0b0b6] mb-3 flex items-center gap-2">
            <Layers className="w-4 h-4 text-[#84ae92]" /> Combined-input model scores
          </h3>
          <div className="grid md:grid-cols-3 gap-4">
            {fusionModels.map((f, idx) => (
              <div
                key={idx}
                className={`p-4 rounded-xl border transition duration-150 ${
                  idx === 0
                    ? 'bg-[#1d1d1f] border-[#84ae92]/35 '
                    : 'bg-[#19191b] border-[rgba(255,255,255,0.07)]'
                }`}
              >
                <div className="flex justify-between items-start mb-2">
                  <span className="font-semibold text-sm text-[#ededed]">{f.name}</span>
                </div>
                <div className="flex gap-4 font-mono text-xs my-2 text-[#b0b0b6]">
                  <div>Acc: <strong className="text-[#ededed]">{f.acc}</strong></div>
                  <div>F1: <strong className="text-[#84ae92]">{f.f1}</strong></div>
                  <div>AUC: <strong className="text-[#a3c0aa]">{f.auc}</strong></div>
                </div>
                <p className="text-[11px] text-[#b0b0b6] mt-2 leading-relaxed">{f.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
