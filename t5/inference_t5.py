import os
os.environ.setdefault("USE_TF", "0")  # container's Keras 3 breaks transformers' TF import
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
tok = AutoTokenizer.from_pretrained("models/t5-aslg")
model = AutoModelForSeq2SeqLM.from_pretrained("models/t5-aslg").cuda()

test_sentances = ["My dog is very cute.", "I love to play basketball.", "The weather is nice today.", "Can you help me with my homework?", "I enjoy reading books in my free time."]
PREFIX = "translate English to ASL Gloss: "

for sent in test_sentances:
    x = tok(PREFIX + sent, return_tensors="pt").to("cuda")
    print(f"English: {sent}")
    print(tok.decode(model.generate(**x, max_new_tokens=64, num_beams=4)[0], skip_special_tokens=True))
    print("\n")
