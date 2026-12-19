"""Labelled evaluation set over three real arXiv papers in tests/data/.

Each item: the paper, a question, and `needle` - text that must appear in a chunk for it to count as a gold
chunk (any chunk containing the needle is relevant). `fact` lists acceptable substrings in a correct answer.
`kind` is "natural" (paraphrased question) or "exact" (quoted phrase / specific token lookup).
Labels are checked against the parsed papers in test_eval_labels.py, so a bad needle fails loudly.
"""

PAPERS = {
    "attention": "tests/data/1706.03762.pdf",   # Attention Is All You Need
    "bert": "tests/data/1810.04805.pdf",        # BERT
    "resnet": "tests/data/1512.03385.pdf",      # Deep Residual Learning
}
TITLES = {"attention": "Attention Is All You Need", "bert": "BERT", "resnet": "Deep Residual Learning"}

LABELLED = [
    # --- Attention Is All You Need
    dict(paper="attention", kind="natural", question="Which optimizer was used to train the Transformer?",
         needle="Adam optimizer", fact=["Adam"]),
    dict(paper="attention", kind="natural", question="How does the model inject information about token positions?",
         needle="sine and cosine functions", fact=["sine", "cosine", "sinusoid"]),
    dict(paper="attention", kind="natural", question="What hardware was used for training and for how long?",
         needle="8 NVIDIA P100 GPUs", fact=["P100"]),
    dict(paper="attention", kind="natural", question="What regularization techniques were applied during training?",
         needle=["Residual Dropout", "Label Smoothing", "three types of regularization"], fact=["dropout"]),
    dict(paper="attention", kind="natural", question="How many identical layers make up the encoder stack?",
         needle="identical layers", fact=["6", "six"]),
    dict(paper="attention", kind="natural", question="Why is self-attention preferred over recurrent layers?",
         needle="maximum path length", fact=["path length", "parallel", "sequential"]),
    dict(paper="attention", kind="natural", question="What BLEU score did the big model reach on English-to-German translation?",
         needle="28.4", fact=["28.4"]),
    dict(paper="attention", kind="exact", question='"warmup_steps" learning rate schedule',
         needle="4000", fact=["4000"]),
    dict(paper="attention", kind="exact", question='"Scaled Dot-Product Attention"',
         needle="Scaled Dot-Product Attention", fact=["scaled dot-product"]),
    # --- BERT
    dict(paper="bert", kind="natural", question="How many parameters does the large BERT model have?",
         needle="340M", fact=["340"]),
    dict(paper="bert", kind="natural", question="Which corpora was BERT pre-trained on?",
         needle="BooksCorpus", fact=["BooksCorpus", "Books"]),
    dict(paper="bert", kind="natural", question="What happens to performance when next sentence prediction is removed?",
         needle="No NSP", fact=["NSP", "next sentence"]),
    dict(paper="bert", kind="natural", question="What batch size and number of epochs are used for GLUE fine-tuning?",
         needle="batch size of 32", fact=["32"]),
    dict(paper="bert", kind="natural", question="What score does BERT reach on the GLUE benchmark?",
         needle="80.5", fact=["80.5"]),
    dict(paper="bert", kind="exact", question='"WordPiece" vocabulary',
         needle="WordPiece", fact=["WordPiece", "30,000", "30000"]),
    dict(paper="bert", kind="exact", question="F1 93.2 SQuAD v1.1",
         needle="93.2", fact=["93.2"]),
    # --- ResNet
    dict(paper="resnet", kind="natural", question="How deep is the deepest network and how does it compare with VGG nets?",
         needle=["152 layers", "152-layer"], fact=["152"]),
    dict(paper="resnet", kind="natural", question="What top-5 error did the ensemble achieve on ImageNet?",
         needle="3.57%", fact=["3.57"]),
    dict(paper="resnet", kind="natural", question="What is the degradation problem?",
         needle="degradation problem", fact=["degrad", "accuracy", "saturat"]),
    dict(paper="resnet", kind="natural", question="What is the bottleneck design?",
         needle="bottleneck", fact=["bottleneck", "1×1", "1x1"]),
    dict(paper="resnet", kind="natural", question="What happens with the 1202-layer network on CIFAR-10?",
         needle="1202", fact=["overfit", "1202"]),
    dict(paper="resnet", kind="natural", question="What weight decay is used for training?",
         needle="0.0001", fact=["0.0001", "1e-4", "10-4"]),
    dict(paper="resnet", kind="exact", question='"degradation problem"',
         needle="degradation problem", fact=["degrad"]),
    dict(paper="resnet", kind="exact", question="1202 layers CIFAR-10",
         needle="1202", fact=["1202"]),
]

# Questions whose answer is not in the paper: the system should say "Not found in the paper."
UNANSWERABLE = [
    ("attention", "Who funded this research?"),
    ("attention", "How well does the model perform on medical image segmentation?"),
    ("bert", "What is the capital of France?"),
    ("bert", "How many GPUs were used to train a reinforcement learning agent?"),
    ("resnet", "What is the accuracy of the model on speech recognition?"),
    ("resnet", "Which programming language was the paper's code written in?"),
]
