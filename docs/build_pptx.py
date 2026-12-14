"""Build NeuroVision AI review deck (.pptx) from the outline. Run: python build_pptx.py"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

HERE = Path(__file__).parent
ROOT = HERE.parent
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
TITLE, BODY = (24, 20, 60), (230, 235, 245)

def bg(slide, rgb):
    fill = slide.background.fill
    fill.solid(); fill.fore_color.rgb = __import__("pptx.dml.color", fromlist=["RGBColor"]).RGBColor(*rgb)

def add_slide(title, bullets, note=""):
    sl = prs.slides.add_slide(prs.slide_layouts[5])
    bg(sl, TITLE)
    tx = sl.shapes.title.text_frame if sl.shapes.title else sl.shapes.add_textbox(Inches(.6), Inches(.2), Inches(12), Inches(.8)).text_frame
    tx.clear(); p = tx.paragraphs[0]; p.text = title; p.font.size = Pt(32); p.font.bold = True; p.font.color.rgb = __import__("pptx.dml.color", fromlist=["RGBColor"]).RGBColor(255,255,255)
    box = sl.shapes.add_textbox(Inches(.7), Inches(1.3), Inches(11.9), Inches(5.5)).text_frame
    box.word_wrap = True
    for i, b in enumerate(bullets):
        p = box.paragraphs[0] if i == 0 else box.add_paragraph()
        p.text = "•  " + b; p.font.size = Pt(19)
        p.font.color.rgb = __import__("pptx.dml.color", fromlist=["RGBColor"]).RGBColor(*BODY)
        p.space_after = Pt(8)
    if note:
        sl.notes_slide.placeholders[1].text = note
    return sl

RGB = __import__("pptx.dml.color", fromlist=["RGBColor"]).RGBColor

# 1 title
sl = prs.slides.add_slide(prs.slide_layouts[5]); bg(sl, TITLE)
t = sl.shapes.add_textbox(Inches(1), Inches(1.2), Inches(11.3), Inches(5)).text_frame
t.word_wrap = True
for txt, sz, bold in [("NeuroVision AI", 54, True), ("MRI + Cognitive Assessment → Multimodal AI → Alzheimer's Risk Screening", 24, False),
                      ("LOW  /  MODERATE  /  HIGH", 28, True), ("Software-only  •  One User Dashboard  •  Vision Transformer + Multimodal Transformer", 18, False),
                      ("⚠ AI-assisted screening only — NOT a medical diagnosis", 18, False)]:
    p = t.paragraphs[0] if txt.startswith("NeuroVision") else t.add_paragraph()
    p.text = txt; p.alignment = PP_ALIGN.CENTER; p.font.size = Pt(sz); p.font.bold = bold
    p.font.color.rgb = RGB(255, 217, 138) if txt.startswith("⚠") else RGB(255, 255, 255)
    p.space_after = Pt(10)

add_slide("Problem & Motivation", [
    "Alzheimer's progresses silently — early risk screening enables timely clinical follow-up",
    "MRI shows structure but not daily function; cognitive tests show function but not structure",
    "Single-modality models miss interactions between brain changes and behavior",
    "Goal: one software-only system fusing BOTH into an explainable risk assessment"],
    "Why multimodal: complementary signals.")
add_slide("Objectives & Scope", [
    "Input: brain MRI (.nii/.nii.gz or slices) + web-based cognitive tests (memory, attention, recall)",
    "Output: LOW / MODERATE / HIGH risk with probabilities + explanation + report",
    "Architecture: Vision Transformer → embeddings; Multimodal Transformer → fusion → risk",
    "Scope lock: ONE user dashboard, no doctor roles; React + FastAPI + PostgreSQL + Docker"])
add_slide("System Architecture", [
    "MRI → preprocessing → Vision Transformer → MRI embedding ─┐",
    "Cognitive test → features → encoder → cognitive embedding ─┴→ Multimodal Transformer → RISK → explainable report → dashboard",
    "Key rule: fuse EMBEDDINGS (rich vectors), never early hard labels",
    "Innovation = learned cross-modal interactions, not MRI score + test score added naively"])
add_slide("MRI Dataset Strategy", [
    "Start: OASIS Kaggle mirrors (CDR 4-class, 1.3 GB; leakage-free 224px splits + metadata)",
    "Final: official OASIS (NIfTI + clinical) or ADNI subset for credibility",
    "Explicit label→risk mapping (Normal→LOW, MCI→MODERATE, AD→HIGH) — documented, never silent",
    "Patient-level splits only: one patient in exactly one of train/val/test (no slice leakage)"],
    "Cite OASIS + Kaggle mirrors; leakage is the #1 student mistake.")
add_slide("MRI Preprocessing Pipeline", [
    "Load 3D volume → orientation normalization (canonical RAS)",
    "Denoise (clip + smooth) → brain extraction / skull-strip → resize (128³)",
    "Intensity normalization (z-score on brain voxels) → augmentation (train only)",
    "Output: clean (1, D, H, W) tensor — identical contract for 3D and 2D-slice paths"])
add_slide("Vision Transformer (replaces CNN)", [
    "3D patches → patch embedding + position → Transformer blocks → attention → MRI embedding [256–768-d]",
    "Pretrained first (MONAI Swin / timm ViT), then fine-tune on Alzheimer's MRI",
    "Colab-Free path: 2D slices + vit_base_patch16_224 with patient-level mean-pooling",
    "Attention maps double as explainability (which regions mattered)"])
add_slide("Cognitive Assessment (web-based)", [
    "Memory: study 8 items → delayed recognition (accuracy + false alarms)",
    "Attention: press on '7' across 40 trials (hits, misses, false alarms, RT mean/std)",
    "Recall: study story → distractor → free reproduction (keyword accuracy)",
    "Output: 10-d feature vector → encoder → cognitive embedding (prototype HTML runs today)"])
sl9 = add_slide("Multimodal Transformer — the innovation", [
    "Inputs: MRI embedding + cognitive embedding (Stage 1 & 2 artifacts)",
    "Fusion: concat + Transformer baseline → cross-attention (MRI queries ↔ cognitive keys)",
    "Modality dropout during training → robust to missing MRI or missing test",
    "Head: joint representation → P(LOW), P(MODERATE), P(HIGH) — probabilities preserved",
    "PROTOTYPE RESULT (synthetic paired cohort, 600 pts): concat F1 0.91 > cog-only 0.89 > MRI-only 0.59 — fusion wins (cross-attn 0.74, needs more data)"])
_p = ROOT / "stage3_multimodal/fusion_out/fusion.png"
if _p.exists():
    try: sl9.shapes.add_picture(str(_p), Inches(7.2), Inches(3.6), Inches(5.4), Inches(3.2))
    except Exception as e: print("img skip", _p, e)
add_slide("Risk Prediction + Explainability", [
    "Never just 'MODERATE' — show distribution (e.g. 0.12 / 0.73 / 0.15) + confidence",
    "Modality contribution % (from cross-attention): MRI 61% / Cognitive 39%",
    "Cognitive indicators (memory/attention/recall) + MRI attention-region highlights",
    "Report: risk, findings, scores, confidence, general recommendations + disclaimer"])
sl11 = add_slide("Stage-1 Results: tuned CNN wins on CPU (REAL MRI)", [
    "Data: Falah/Alzheimer_MRI (5,120 train / 1,280 test), 80px, class-balanced, from-scratch",
    "4-class — BigCNN: acc 0.58 / F1 0.62 / AUC 0.82  vs  BigViT: acc 0.53 / F1 0.37 / AUC 0.77",
    "Moderate caught 13/15 (F1 0.93); Mild-vs-Moderate subset AUC 0.98 — Mild/VeryMild is the hard edge",
    "Lesson: from-scratch ViT underfits on CPU budget — pretrained ViT-Base/224 on GPU is next"])
for img, left in [("experiments/prod_out/prod_compare.png", 6.6), ("experiments/prod_out/prod_confusion.png", 10.0)]:
    p = ROOT / img
    if p.exists():
        try: sl11.shapes.add_picture(str(p), Inches(left), Inches(3.4), Inches(2.9), Inches(2.9))
        except Exception as e: print("img skip", p, e)
add_slide("Evaluation: comparison tables (filled — see appendix caveats)", [
    "MRI models (REAL): CNN acc 0.58 / F1 0.62 / AUC 0.82 vs ViT 0.53 / 0.37 / AUC 0.77 — CNN ships (best_cnn.pt)",
    "Mild-vs-Moderate subset: acc 0.99 / AUC 0.98 (n=187) — the key clinical boundary works",
    "Fusion (synthetic paired): concat F1 0.91 > cog-only 0.89 > MRI-only 0.59 — multimodal wins",
    "Next rung: pretrained ViT-Base/224 on GPU + OASIS patient-level splits via the Colab notebook"])
add_slide("Application & Deployment (built AFTER the AI validates)", [
    "Frontend: React + Tailwind — Home → Dashboard → Upload / Test / Processing / Results / Report",
    "Backend: FastAPI — POST /upload-mri, /cognitive-test, /predict; GET /result/{id}, /report/{id}",
    "Database: PostgreSQL — User / Assessment / Report (minimal sensitive data)",
    "Deploy: Docker Compose — frontend + api + db + ai service (ViT + multimodal)"])
add_slide("Timeline & Current Status", [
    "S1 AI prototype ✅ (this review): preprocessing + ViT + baselines + Colab pipeline",
    "S2 Cognitive AI (next): finalize web tests → encoder → stability checks",
    "S3 Multimodal fusion → S4 explainability + report → S5 app → S6 Docker deploy",
    "Rule: no website until the ViT proves useful representations — polished UI can't fix a weak core"])
add_slide("Conclusion", [
    "Today: production CNN (F1 0.62, Moderate 13/15) serves uploads via FastAPI + explainable reports",
    "Next: GPU-pretrained ViT on OASIS patient-level splits, real paired fusion data, React dashboard",
    "Contribution: multimodal fusion with explainability for Alzheimer's RISK screening",
    "⚠ Screening only — not a medical diagnosis. References: OASIS (Marcus et al.), ADNI, OASIS Kaggle mirrors"])

out = HERE / "NeuroVisionAI_Review.pptx"
prs.save(out)
print(f"saved -> {out} ({len(prs.slides)} slides)")
