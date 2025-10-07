from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
from functools import lru_cache
import os

DEFAULT_MODEL = os.getenv("DSM_MODEL", "google/flan-t5-base")
MAX_INPUT_TOKENS = int(os.getenv("DSM_MAX_INPUT", "1024"))
MAX_SUMMARY_TOKENS = int(os.getenv("DSM_MAX_SUMMARY", "128"))
NUM_BEAMS = int(os.getenv("DSM_NUM_BEAMS", "4"))


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def _load_model_and_tokenizer(model_name: str = DEFAULT_MODEL):
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    model = model.to(_device())
    model.eval()
    return tokenizer, model


def get_summarizer(model_name: str = DEFAULT_MODEL):
    tokenizer, model = _load_model_and_tokenizer(model_name)

    def summarize(text: str) -> str:
        prompt = "Summarize the following conversation:\n" + text
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=MAX_INPUT_TOKENS,
            truncation=True,
        ).input_ids.to(model.device)
        with torch.no_grad():
            output = model.generate(
                inputs,
                max_length=MAX_SUMMARY_TOKENS,
                num_beams=NUM_BEAMS,
                early_stopping=True,
                no_repeat_ngram_size=3,
                length_penalty=1.0,
            )
        return tokenizer.decode(output[0], skip_special_tokens=True)

    return summarize