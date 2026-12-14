import React, { useState, useEffect, useRef } from 'react';
import { Brain, CheckCircle2, Play, Zap } from 'lucide-react';

const WORDS_POOL = [
  "Apple", "Chair", "River", "Book", "Tiger", "Piano", "Cloud", "Bridge",
  "Knife", "Garden", "Train", "Moon", "Coin", "Forest", "Bottle", "Watch",
  "Horse", "Candle", "Ocean", "Ladder"
];

const PRESETS = {
  healthy: {
    label: "Low-risk example",
    vector: [1.0, 1.0, 0.0, 0.95, 0.02, 0.38, 0.05, 0.0, 0.85, 4.0],
    desc: "Example inputs for memory, attention, and recall."
  },
  mild: {
    label: "Moderate-risk example",
    vector: [0.625, 0.714, 2.0, 0.70, 0.12, 0.62, 0.15, 2.0, 0.50, 2.0],
    desc: "Example inputs for memory, attention, and recall."
  },
  advanced: {
    label: "High-risk example",
    vector: [0.25, 0.40, 5.0, 0.40, 0.35, 0.89, 0.28, 4.0, 0.15, 1.0],
    desc: "Example inputs for memory, attention, and recall."
  }
};

export default function CognitiveAssessment({ onComplete, isSubmitting }) {
  const [mode, setMode] = useState('choose'); // 'choose' | 'interactive' | 'preset'
  const [step, setStep] = useState(1); // 1: memory, 2: attention, 3: recall, 4: summary

  // Test 1: Memory
  const [memState, setMemState] = useState('intro'); // 'intro' | 'study' | 'test'
  const [memShown, setMemShown] = useState([]);
  const [memOptions, setMemOptions] = useState([]);
  const [memSelected, setMemSelected] = useState(new Set());
  const [memTimer, setMemTimer] = useState(10);

  // Test 2: Attention
  const [attRunning, setAttRunning] = useState(false);
  const [currentDigit, setCurrentDigit] = useState('–');
  const [attResults, setAttResults] = useState([]);
  const trialIndexRef = useRef(0);
  const trialStimulusRef = useRef(null);
  const trialTimeRef = useRef(0);
  const trialRespondedRef = useRef(false);
  const attTimerRef = useRef(null);
  const attGapTimerRef = useRef(null);

  // Test 3: Recall
  const [recState, setRecState] = useState('intro'); // 'intro' | 'study' | 'countdown' | 'test'
  const [recTimer, setRecTimer] = useState(8);
  const [recInput, setRecInput] = useState('');

  // Final features
  const [featureVector, setFeatureVector] = useState(null);

  // --- MEMORY TEST LOGIC ---
  const startMemoryTest = () => {
    const shuffled = [...WORDS_POOL].sort(() => Math.random() - 0.5);
    const shown = shuffled.slice(0, 8);
    const distractors = shuffled.slice(8, 16);
    const options = [...shown, ...distractors].sort(() => Math.random() - 0.5);
    setMemShown(shown);
    setMemOptions(options);
    setMemSelected(new Set());
    setMemState('study');
    setMemTimer(10);
  };

  useEffect(() => {
    let t;
    if (memState === 'study' && memTimer > 0) {
      t = setTimeout(() => setMemTimer(memTimer - 1), 1000);
    } else if (memState === 'study' && memTimer === 0) {
      setMemState('test');
    }
    return () => clearTimeout(t);
  }, [memState, memTimer]);

  const toggleWord = (word) => {
    const next = new Set(memSelected);
    if (next.has(word)) next.delete(word);
    else next.add(word);
    setMemSelected(next);
  };

  const submitMemoryTest = () => {
    setStep(2);
  };

  // --- ATTENTION TEST LOGIC ---
  const startAttentionTest = () => {
    setAttRunning(true);
    setAttResults([]);
    trialIndexRef.current = 0;
    runTrial();
  };

  const runTrial = () => {
    if (trialIndexRef.current >= 12) {
      setAttRunning(false);
      setCurrentDigit('DONE');
      setStep(3);
      return;
    }
    const isTarget = Math.random() < 0.35;
    const digit = isTarget ? 7 : Math.floor(Math.random() * 9) + 1 === 7 ? 4 : Math.floor(Math.random() * 9) + 1;
    trialStimulusRef.current = digit;
    trialTimeRef.current = performance.now();
    trialRespondedRef.current = false;
    setCurrentDigit(digit);

    attTimerRef.current = setTimeout(() => {
      if (trialStimulusRef.current === 7 && !trialRespondedRef.current) {
        setAttResults(prev => [...prev, { target: true, hit: false, rt: null }]);
      }
      trialIndexRef.current += 1;
      if (trialIndexRef.current < 12) {
        setCurrentDigit('–');
        attGapTimerRef.current = setTimeout(runTrial, 200);
      } else {
        setAttRunning(false);
        setCurrentDigit('DONE');
        setStep(3);
      }
    }, 800);
  };

  const handleAttentionPress = () => {
    if (!attRunning || trialRespondedRef.current) return;
    trialRespondedRef.current = true;
    const rt = (performance.now() - trialTimeRef.current) / 1000;
    const isTarget = trialStimulusRef.current === 7;
    setAttResults(prev => [...prev, { target: isTarget, hit: isTarget, rt }]);
  };

  useEffect(() => {
    if (!attRunning) return;
    const onKeyDown = (e) => {
      if (e.code === 'Space') {
        e.preventDefault();
        handleAttentionPress();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [attRunning]);

  useEffect(() => {
    return () => {
      clearTimeout(attTimerRef.current);
      clearTimeout(attGapTimerRef.current);
    };
  }, []);

  // --- RECALL TEST LOGIC ---
  const startRecallStudy = () => {
    setRecState('study');
    setRecTimer(10);
  };

  useEffect(() => {
    let t;
    if (recState === 'study' && recTimer > 0) {
      t = setTimeout(() => setRecTimer(recTimer - 1), 1000);
    } else if (recState === 'study' && recTimer === 0) {
      setRecState('countdown');
      setRecTimer(5);
    } else if (recState === 'countdown' && recTimer > 0) {
      t = setTimeout(() => setRecTimer(recTimer - 1), 1000);
    } else if (recState === 'countdown' && recTimer === 0) {
      setRecState('test');
    }
    return () => clearTimeout(t);
  }, [recState, recTimer]);

  const submitRecall = () => {
    const keywords = ["park", "dog", "ball", "sunny", "friend"];
    const lower = recInput.toLowerCase();
    const found = keywords.filter(k => lower.includes(k)).length;

    const tp = Array.from(memSelected).filter(w => memShown.includes(w)).length;
    const fp = Array.from(memSelected).filter(w => !memShown.includes(w)).length;
    const memAcc = tp / 8;
    const memPrec = memSelected.size > 0 ? tp / memSelected.size : 0;

    const hits = attResults.filter(r => r.target && r.hit).length;
    const nTargets = attResults.filter(r => r.target).length || 1;
    const falseAlarms = attResults.filter(r => !r.target && r.hit).length;
    const nNonTargets = attResults.filter(r => !r.target).length || 1;
    const rts = attResults.filter(r => r.hit && r.rt).map(r => r.rt);
    const rtMean = rts.length ? rts.reduce((a, b) => a + b, 0) / rts.length : 0.58;
    const rtStd = rts.length > 1 ? 0.08 : 0.05;
    const misses = nTargets - hits;

    const recallAcc = found / keywords.length;

    const vec = [
      Math.min(1.0, Math.max(0, memAcc)),
      Math.min(1.0, Math.max(0, memPrec)),
      fp,
      hits / nTargets,
      falseAlarms / nNonTargets,
      parseFloat(rtMean.toFixed(3)),
      parseFloat(rtStd.toFixed(3)),
      misses,
      parseFloat(recallAcc.toFixed(3)),
      found
    ];

    setFeatureVector(vec);
    setStep(4);
  };

  const handleApplyPreset = (key) => {
    const preset = PRESETS[key];
    setFeatureVector(preset.vector);
    onComplete({ feature_vector: preset.vector });
  };

  return (
    <div className="premium-card rounded-2xl p-6">
      <div className="flex flex-wrap items-center justify-between pb-4 border-b border-[rgba(255,255,255,0.07)] mb-6 gap-3">
        <div className="flex items-center gap-3">
          <div className="p-3 bg-[#252527] text-[#84ae92] rounded-xl border border-[#84ae92]/25 ">
            <Brain className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-xl font-semibold tracking-tight text-[#ededed]">Cognitive assessment</h2>
              <span className="px-2 py-0.5 text-[10px] font-mono bg-[#252527] text-[#a3c0aa] rounded border border-[#84ae92]/25">
                10 features
              </span>
            </div>
            <p className="text-xs text-[#b0b0b6]">
              Standardized 3-tier neuropsychological battery (Memory, Continuous Attention, Delayed Recall)
            </p>
          </div>
        </div>

        <div className="flex gap-2 font-mono">
          <button
            onClick={() => setMode('preset')}
            className={`px-3 py-1.5 text-xs font-semibold rounded-lg transition duration-150 cursor-pointer ${
              mode === 'preset' ? 'btn-primary' : 'btn-secondary'
            }`}
          >
            Presets
          </button>
          <button
            onClick={() => { setMode('interactive'); setStep(1); setMemState('intro'); }}
            className={`px-3 py-1.5 text-xs font-semibold rounded-lg transition duration-150 cursor-pointer ${
              mode === 'interactive' ? 'btn-primary' : 'btn-secondary'
            }`}
          >
            Run assessment
          </button>
        </div>
      </div>

      {mode === 'choose' && (
        <div className="grid md:grid-cols-2 gap-5 py-3">
          <button
            type="button"
            onClick={() => { setMode('interactive'); setStep(1); setMemState('intro'); }}
            className="w-full p-6 bg-[#19191b] border border-[rgba(255,255,255,0.07)] hover:border-[#84ae92]/40 rounded-xl cursor-pointer transition-colors duration-150 group text-left"
          >
            <div className="w-12 h-12 bg-[#252527] text-[#84ae92] rounded-xl border border-[#84ae92]/25 flex items-center justify-center mb-4 group-hover:scale-105 transition duration-200">
              <Play className="w-5 h-5 fill-current" />
            </div>
            <h3 className="text-base font-semibold text-[#ededed] mb-1.5 group-hover:text-[#84ae92] transition duration-200">
              Interactive assessment
            </h3>
            <p className="text-xs text-[#b0b0b6] leading-relaxed mb-4">
              Complete the word memory, attention, and delayed recall activities.
            </p>
            <span className="text-xs font-mono font-semibold text-[#84ae92] flex items-center gap-1 group-hover:translate-x-0.5 transition duration-200">
              Start assessment →
            </span>
          </button>

          <button
            type="button"
            onClick={() => setMode('preset')}
            className="w-full p-6 bg-[#19191b] border border-[rgba(255,255,255,0.07)] hover:border-[#84ae92]/40 rounded-xl cursor-pointer transition-colors duration-150 group text-left"
          >
            <div className="w-12 h-12 bg-[#252527] text-[#84ae92] rounded-xl border border-[#84ae92]/25 flex items-center justify-center mb-4 group-hover:scale-105 transition duration-200">
              <Zap className="w-5 h-5" />
            </div>
            <h3 className="text-base font-semibold text-[#ededed] mb-1.5 group-hover:text-[#84ae92] transition duration-200">
              Example profiles
            </h3>
            <p className="text-xs text-[#b0b0b6] leading-relaxed mb-4">
              Use example feature values to preview the screening workflow.
            </p>
            <span className="text-xs font-mono font-semibold text-[#84ae92] flex items-center gap-1 group-hover:translate-x-0.5 transition duration-200">
              View example profiles →
            </span>
          </button>
        </div>
      )}

      {/* QUICK PRESETS VIEW */}
      {mode === 'preset' && (
        <div className="space-y-4">
          <div className="grid md:grid-cols-3 gap-4">
            {Object.entries(PRESETS).map(([k, p]) => (
              <div
                key={k}
                className="p-4 bg-[#19191b] border border-[rgba(255,255,255,0.07)] rounded-xl flex flex-col justify-between group"
              >
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="font-semibold text-[#ededed] text-xs group-hover:text-[#84ae92] transition duration-200">{p.label}</span>
                  </div>
                  <p className="text-[11px] text-[#b0b0b6] mb-3 leading-relaxed">{p.desc}</p>
                </div>
                <button
                  disabled={isSubmitting}
                  onClick={() => handleApplyPreset(k)}
                  className="w-full py-2 btn-primary text-xs rounded-lg cursor-pointer"
                >
                  Use this profile
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* INTERACTIVE MODE */}
      {mode === 'interactive' && (
        <div className="space-y-5">
          {/* Progress Header */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {['1 · Memory', '2 · Attention', '3 · Recall', '4 · Summary'].map((title, idx) => (
              <div
                key={idx}
                className={`py-2 text-center text-xs font-semibold rounded-lg border transition duration-150 ${
                  step === idx + 1
                    ? 'bg-[#252527] border-[#84ae92]/40 text-[#84ae92]'
                    : step > idx + 1
                    ? 'bg-[#19191b] border-[#84ae92]/25 text-[#84ae92]/70'
                    : 'bg-[#19191b] border-[rgba(255,255,255,0.06)] text-[#b0b0b6]/60'
                }`}
              >
                {title}
              </div>
            ))}
          </div>

          {/* STEP 1: MEMORY */}
          {step === 1 && (
            <div className="p-5 bg-[#19191b] rounded-xl border border-[rgba(255,255,255,0.07)]">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold text-[#ededed]  font-mono">
                  Visual word memory
                </h3>
                {memState === 'study' && (
                  <span className="px-3 py-1 bg-[#252527] border border-[#84ae92]/30 rounded-full text-xs font-mono text-[#84ae92]">
                    ⏱ Memorize: {memTimer}s remaining
                  </span>
                )}
              </div>

              {memState === 'intro' && (
                <div className="text-center py-6">
                  <p className="text-xs text-[#b0b0b6] mb-5 max-w-md mx-auto">
                    You will be presented with 8 stimulus words for 10 seconds. Retain them in memory, then identify them from a randomized array.
                  </p>
                  <button onClick={startMemoryTest} className="btn-primary px-6 py-2.5 text-xs rounded-xl cursor-pointer">
                    Start word study
                  </button>
                </div>
              )}

              {memState === 'study' && (
                <div className="grid grid-cols-4 gap-3 my-4">
                  {memShown.map((w, i) => (
                    <div
                      key={i}
                      className="p-4 bg-[#252527] text-center font-semibold text-[#ededed] rounded-xl border border-[#84ae92]/30 text-sm "
                    >
                      {w}
                    </div>
                  ))}
                </div>
              )}

              {memState === 'test' && (
                <div>
                  <p className="text-xs text-[#b0b0b6] mb-3 font-mono">
                    Select the 8 words shown earlier
                  </p>
                  <div className="grid grid-cols-4 gap-2 mb-4">
                    {memOptions.map((w, i) => {
                      const sel = memSelected.has(w);
                      return (
                        <button
                          key={i}
                          onClick={() => toggleWord(w)}
                          className={`p-3 text-xs rounded-lg font-mono font-medium transition duration-150 border cursor-pointer ${
                            sel
                              ? 'bg-[#252527] border-[#84ae92] text-[#84ae92] '
                              : 'bg-[#1d1d1f] border-[rgba(255,255,255,0.07)] text-[#b0b0b6] hover:border-[#84ae92]/40'
                          }`}
                        >
                          {w}
                        </button>
                      );
                    })}
                  </div>
                  <div className="flex justify-between items-center pt-2 border-t border-[rgba(255,255,255,0.07)]">
                    <span className="text-xs font-mono text-[#84ae92]">
                      Selected: {memSelected.size} of 8 words
                    </span>
                    <button
                      onClick={submitMemoryTest}
                      className="btn-primary px-5 py-2 text-xs rounded-lg cursor-pointer"
                    >
                      Continue to attention →
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* STEP 2: ATTENTION */}
          {step === 2 && (
            <div className="p-6 bg-[#19191b] rounded-xl border border-[rgba(255,255,255,0.07)] text-center">
              <div className="flex justify-between items-center mb-4">
                <span className="text-xs font-mono font-semibold text-[#84ae92]">
                  Continuous attention
                </span>
                <span className="text-xs font-mono text-[#b0b0b6]">
                  Target: 7
                </span>
              </div>
              <p className="text-xs text-[#b0b0b6] mb-4">
                Digits flash every 800ms. Press the trigger button or Spacebar ONLY when you spot the number <strong>7</strong>.
              </p>

              {/* High-tech display */}
              <div className="my-6 p-6 bg-[#141415] rounded-2xl border border-[rgba(255,255,255,0.08)] max-w-xs mx-auto ">
                <div className="text-8xl font-mono font-semibold text-[#84ae92]  min-h-[112px] flex items-center justify-center">
                  {currentDigit}
                </div>
              </div>

              {!attRunning && currentDigit !== 'DONE' ? (
                <button
                  onClick={startAttentionTest}
                  className="btn-primary px-8 py-3 text-xs font-semibold rounded-xl cursor-pointer"
                >
                  Start attention activity
                </button>
              ) : (
                <button
                  onClick={handleAttentionPress}
                  disabled={!attRunning}
                  className={`w-full max-w-md py-4 text-sm font-mono font-semibold rounded-xl transition duration-150 ${
                    attRunning
                      ? 'bg-[#84ae92] text-[#141415]  active:scale-95 cursor-pointer'
                      : 'bg-[#252527] text-[#b0b0b6]/40 border border-[rgba(255,255,255,0.06)] cursor-not-allowed'
                  }`}
                >
                  Press when you see 7
                </button>
              )}
            </div>
          )}

          {/* STEP 3: RECALL */}
          {step === 3 && (
            <div className="p-5 bg-[#19191b] rounded-xl border border-[rgba(255,255,255,0.07)]">
              <span className="text-xs font-mono font-semibold text-[#84ae92] block mb-3">
                Delayed story recall
              </span>

              {recState === 'intro' && (
                <div className="text-center py-6">
                  <p className="text-xs text-[#b0b0b6] mb-5 max-w-md mx-auto">
                    You will read a short narrative context. Following a brief distractor pause, reproduce all details you recall.
                  </p>
                  <button onClick={startRecallStudy} className="btn-primary px-6 py-2.5 text-xs rounded-xl cursor-pointer">
                    Read the story
                  </button>
                </div>
              )}

              {recState === 'study' && (
                <div className="text-center py-4">
                  <span className="text-xs font-mono text-[#84ae92]  block mb-3">
                    Reading Phase · {recTimer}s left
                  </span>
                  <div className="p-4 bg-[#252527] rounded-xl border border-[rgba(255,255,255,0.08)] text-[#ededed] text-sm leading-relaxed max-w-lg mx-auto">
                    "On a sunny afternoon, a friend took his playful dog for a walk in the quiet park. They threw a red ball across the grassy lawn."
                  </div>
                </div>
              )}

              {recState === 'countdown' && (
                <div className="text-center py-8">
                  <p className="text-xs font-mono text-[#b0b0b6]  mb-2">Recall delay</p>
                  <div className="text-6xl font-mono font-semibold text-[#84ae92]">{recTimer}</div>
                </div>
              )}

              {recState === 'test' && (
                <div className="space-y-3">
                  <p className="text-xs text-[#b0b0b6]">
                    Write what you remember about the setting, people, and events
                  </p>
                  <textarea
                    rows={3}
                    value={recInput}
                    onChange={(e) => setRecInput(e.target.value)}
                    placeholder="For example: a sunny day, a walk in the park, and a red ball"
                    className="w-full bg-[#141415] border border-[rgba(255,255,255,0.1)] rounded-xl p-3 text-xs text-[#ededed] font-mono focus:border-[#84ae92] focus:ring-1 focus:ring-[#84ae92]/40 outline-none transition"
                  />
                  <div className="flex justify-end">
                    <button
                      onClick={submitRecall}
                      className="btn-primary px-6 py-2 text-xs rounded-lg cursor-pointer"
                    >
                      Continue to summary →
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* STEP 4: SUMMARY & VECTOR VIEW */}
          {step === 4 && featureVector && (
            <div className="p-5 bg-[#19191b] rounded-xl border border-[#84ae92]/30 space-y-4">
              <div className="flex items-center gap-2 text-[#84ae92] text-sm font-semibold font-mono">
                <CheckCircle2 className="w-5 h-5" /> Cognitive inputs are ready
              </div>
              <p className="text-xs text-[#b0b0b6]">
                10 cognitive features prepared for the combined result
              </p>
              <div className="bg-[#141415] p-3 rounded-lg border border-[rgba(255,255,255,0.07)] font-mono text-xs text-[#84ae92] overflow-x-auto">
                [{featureVector.map(v => typeof v === 'number' ? v.toFixed(3) : v).join(', ')}]
              </div>
              <button
                disabled={isSubmitting}
                onClick={() => onComplete({ feature_vector: featureVector })}
                className="w-full py-3 btn-primary text-xs font-semibold rounded-xl cursor-pointer"
              >
                {isSubmitting ? 'Submitting responses...' : 'Submit cognitive responses →'}
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
