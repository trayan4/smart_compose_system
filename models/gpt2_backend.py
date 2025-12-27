import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch.nn.functional as F
from models.base import BaseSmartComposeModel

if torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


class GPT2SmartComposeModel(BaseSmartComposeModel):

    supports_token_count = True

    def __init__(self, model_path="./distilgpt2_smart_compose_finetuned/checkpoint-626"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path).to(DEVICE)
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @torch.no_grad()
    def generate(self, context, max_new_tokens=3):
        # print('Generating with GPT2SmartComposeModel')
        inputs = self.tokenizer(
            context,
            return_tensors="pt",
            truncation=True,
            max_length=128
        ).to(DEVICE)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_k=20,
            temperature=0.8,
            pad_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True
        )

        gen_token_ids = outputs.sequences[0][inputs["input_ids"].shape[-1]:]
        text = self.tokenizer.decode(gen_token_ids, skip_special_tokens=True)

        token_probs = []
        for score, token_id in zip(outputs.scores, gen_token_ids):
            probs = F.softmax(score[0], dim=-1)
            token_probs.append(probs[token_id].item())

        confidence = sum(token_probs) / len(token_probs)

        return text.strip(), confidence
