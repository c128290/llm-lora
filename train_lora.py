
import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType

BASE_MODEL = os.environ.get("BASE_MODEL", "meta-llama/Llama-2-7b-hf")
DATASET = os.environ.get("DATASET", "tatsu-lab/alpaca")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/mnt/output/peft")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 1))
EPOCHS = int(os.environ.get("EPOCHS", 1))
LR = float(os.environ.get("LR", 2e-4))
MAX_LEN = int(os.environ.get("MAX_LEN", 512))

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    torch_dtype=torch.bfloat16
)

peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1
)
model = get_peft_model(model, peft_config)

dataset = load_dataset(DATASET)
def tokenize(batch):
    return tokenizer(batch["instruction"], padding="max_length", truncation=True, max_length=MAX_LEN)

tokenized_dataset = dataset["train"].map(tokenize, batched=True)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    logging_dir=f"{OUTPUT_DIR}/logs",
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2,
    fp16=False,
    bf16=True,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer
)

trainer.train()
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("✅ LoRA fine-tuning hotový, artefakty uložené v:", OUTPUT_DIR)
