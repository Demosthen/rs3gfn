"""Synthesizability reward model: frozen MolFormer-XL encoder + linear head."""

import torch
from torch import nn
from transformers import AutoTokenizer, AutoModel

MODEL_ID = "ibm-research/MoLFormer-XL-both-10pct"
# main's remote code imports transformers.masking_utils, absent in the pinned
# transformers 4.32.1; this is the last revision that loads under it.
REVISION = "7b12d946c181"


class RewardModel(nn.Module):
    """List of SMILES -> synthesizability probability, shape (B,)."""

    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__()
        self.dev = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        self.encoder = AutoModel.from_pretrained(
            MODEL_ID, revision=REVISION, deterministic_eval=True, trust_remote_code=True
        ).to(device).requires_grad_(False)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1).to(device)

    def forward(self, smiles):
        batch = self.tokenizer(
            list(smiles), padding=True,
            return_token_type_ids=False,  # pinned modeling code rejects this kwarg
            return_tensors="pt",
        ).to(self.dev)
        self.encoder.eval()  # frozen: never let dropout fire
        with torch.no_grad():
            emb = self.encoder(**batch).pooler_output
        return torch.sigmoid(self.head(emb)).squeeze(-1)
    
    def save(self, path):
        """Save the model to a path."""
        torch.save(self.state_dict(), path)

    def load(self, path):
        """Load the model from a path."""
        self.load_state_dict(torch.load(path, map_location=self.dev))
