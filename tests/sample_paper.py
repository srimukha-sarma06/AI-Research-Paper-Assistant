"""Builds a small synthetic research-paper PDF with known facts for retrieval tests."""
import io

from reportlab.lib.pagesizes import letter
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from reportlab.lib.styles import ParagraphStyle

BODY = ParagraphStyle("b", fontName="Helvetica", fontSize=10, leading=13)
H = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=12, leading=15, spaceBefore=10)
T = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=18, leading=22)

SECTIONS = [
    ("Abstract", "We present GraphLoom, a graph neural network for predicting protein binding affinity. "
     "GraphLoom reaches a Pearson correlation of 0.87 on the PDBbind benchmark and runs three times faster than prior systems."),
    ("1. Introduction", "Predicting how strongly a drug candidate binds to a protein is central to drug discovery. "
     "Existing scoring functions are slow and inaccurate. Our main contributions are a sparse message passing scheme, "
     "a contrastive pretraining objective, and an open benchmark split that avoids data leakage."),
    ("2. Related Work", "Earlier work such as DeepDTA used convolutional networks over SMILES strings. "
     "Docking-based methods like AutoDock Vina rely on hand crafted energy terms. Our approach differs by learning directly from 3D structure."),
    ("3. Method", "GraphLoom represents each complex as a heterogeneous graph whose nodes are atoms and edges are bonds or spatial contacts within 5 angstroms. "
     "Message passing uses edge-gated attention with 6 layers and hidden size 256. The model is pretrained with an InfoNCE contrastive loss "
     "and finetuned with a mean squared error objective using the AdamW optimizer and a learning rate of 3e-4."),
    ("4. Experiments", "We evaluate on PDBbind v2020 with 19,000 complexes and the CASF-2016 core set. Baselines are DeepDTA, Pafnucy and AutoDock Vina. "
     "Metrics are Pearson correlation, RMSE and inference latency measured on a single NVIDIA A100 GPU."),
    ("5. Results", "GraphLoom achieves a Pearson correlation of 0.87 and an RMSE of 1.12 on CASF-2016, compared with 0.79 for Pafnucy. "
     "Removing the contrastive pretraining step lowers correlation to 0.82 in our ablation study. Inference takes 12 milliseconds per complex."),
    ("6. Conclusion", "We introduced GraphLoom and showed state of the art binding affinity prediction. "
     "A limitation is that the method needs a crystal structure of the complex. Future work will explore predicted structures from AlphaFold."),
    ("References", "[1] Ozturk et al. DeepDTA. 2018. [2] Stepniewska-Dziubinska et al. Pafnucy. 2018."),
]


def build_pdf() -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    story = [Paragraph("GraphLoom: Fast Protein Binding Affinity Prediction", T), Spacer(1, 10)]
    for title, body in SECTIONS:
        story += [Paragraph(title, H), Paragraph(body, BODY)]
    doc.build(story)
    return buf.getvalue()
