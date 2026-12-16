from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

text = "The capital of Italy is"
inputs = tokenizer.encode(text, return_tensors="pt")
print("Token ids:", inputs)
print("Shape: ", inputs.shape)

with torch.no_grad():
    outputs = model(inputs)
logits = outputs.logits
print("Logits shape:", logits.shape)

LAST_LOGITS = logits[:, -1, :]
next_token_id = torch.argmax(LAST_LOGITS)
print("Next token id:", next_token_id.item())
print("Next token: ", repr(tokenizer.decode(next_token_id)))

