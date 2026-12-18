"""ChemDFM-R is a chemistry reasoning model.

We use it in S3-GFN to edit the replay buffers. It writes a <think> span and
then an <answer> span, so this module loads the model and parses those spans.
Decoding settings come from the model card.
"""

import re

import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

MODEL = "OpenDFM/ChemDFM-R-14B"

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# System prompt from the ChemDFM-R model card.
SYSTEM = (
    "You are a helpful assistant that is good at reasoning. You always "
    "reason thoroughly before giving response. The reasoning process and "
    "answer are enclosed within <think> </think> and <answer> </answer> "
    "tags, respectively.\ni.e.,\n<think>\nreasoning process here\n</think>\n"
    "<answer>\nanswer here\n</answer>"
)

# Shorter prompt. Crossover was run with this one.
SYSTEM_TERSE = (
    "You are a chemistry expert. Think step by step inside <think> tags, "
    "then give your final answer inside <answer> tags."
)


def canonical(smiles, isomeric=True):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=isomeric)


def extract_smiles(answer):
    """Find a SMILES in the answer text."""
    text = answer.strip().strip("`").strip()
    if not text:
        return None
    if Chem.MolFromSmiles(text) is not None:
        return text
    # Otherwise take the longest token that parses.
    best = None
    for token in re.split(r"[\s,;]+", text):
        token = token.strip(".`'\"()[]")
        if len(token) >= 3 and Chem.MolFromSmiles(token) is not None:
            if best is None or len(token) > len(best):
                best = token
    return best


def _chat_template(model_name):
    """ChemDFM-R keeps its chat template in chat_template.jinja. transformers
    does not load it on its own, and without it the model stops emitting the
    tags."""
    from transformers.utils import cached_file

    try:
        return open(cached_file(model_name, "chat_template.jinja")).read()
    except Exception:
        return None


class ChemDFM:
    """Loads the model once and runs prompts through it."""

    def __init__(self, model_name=MODEL, device="cuda", batch_size=8,
                 max_new_tokens=1024, system=SYSTEM):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.system = system

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.template = _chat_template(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16).to(device).eval()

    def chat(self, prompt, prefix=""):
        """Build the chat string. prefix forces the start of the reply."""
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.system},
             {"role": "user", "content": prompt}],
            chat_template=self.template, tokenize=False, add_generation_prompt=True)
        return text + prefix

    @torch.no_grad()
    def complete(self, chats, max_new_tokens=None):
        """Raw completions, one per chat string."""
        budget = max_new_tokens or self.max_new_tokens
        out = []
        for i in range(0, len(chats), self.batch_size):
            enc = self.tokenizer(chats[i:i + self.batch_size], return_tensors="pt",
                                 padding=True, add_special_tokens=False).to(self.device)
            gen = self.model.generate(
                **enc, max_new_tokens=budget, do_sample=True,
                top_k=20, top_p=0.9, temperature=0.9, repetition_penalty=1.05,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id, use_cache=True)
            out += self.tokenizer.batch_decode(
                gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out

    def ask(self, prompts):
        """Prompt to SMILES. None where nothing parses."""
        out = []
        for text in self.complete([self.chat(p) for p in prompts]):
            m = ANSWER_RE.search(text)
            smi = extract_smiles(m.group(1)) if m else None
            out.append(canonical(smi, isomeric=False) if smi else None)
        return out
