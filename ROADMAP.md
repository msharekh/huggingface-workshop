# Hugging Face with Python: A Beginner's Roadmap

A step-by-step study plan for learning Hugging Face with Python. Each stage builds on the one before it. Do the stages in order, and write a small script for every topic before you move on.

**Complexity levels**

| Level | Meaning |
|---|---|
| 🟢 Beginner | A few lines of code. No ML background needed. |
| 🟡 Intermediate | You need to understand the inputs and outputs, and how to fix basic errors. |
| 🔴 Advanced | Training, GPUs and memory tuning. Some ML theory helps. |

---

## Stage 0: Setup and the Hub (🟢)

### 0.1 What Hugging Face is
- **Description:** Hugging Face is a platform (the "Hub") that hosts more than a million free models, datasets and demo apps ("Spaces"). It also maintains Python libraries for using them (`transformers`, `datasets`, `diffusers` and others).
- **Goal:** Browse https://huggingface.co/models, filter by *Task*, and open a few **model cards**. A model card is the README that explains what a model does, its license and its limits.

### 0.2 Environment setup
- **Description:** Create an isolated Python environment and install the core libraries.
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
```
- **Intel Mac note:** PyTorch's last Intel-Mac build is 2.2.2, and it only supports Python ≤ 3.12. The newest `transformers` (5.x) needs torch ≥ 2.6. That's why [requirements.txt](requirements.txt) pins `torch==2.2.2`, `numpy<2`, `transformers<5` and `pyarrow<20`. The models run on the CPU, which is fine for the small models in this roadmap.
- **Tip:** On an Apple Silicon Mac (M1 or later) you don't need these pins, and PyTorch can use the GPU (`device="mps"`).

### 0.3 Account and access token
- **Description:** Sign up, create a *Read* token (Settings → Access Tokens), then log in. Gated models (such as Llama) and uploading your own work need this token.
```bash
huggingface-cli login
```

---

## Stage 1: The `pipeline()` (🟢), your first models

The `pipeline` is the easiest way in: a single function that downloads a model and runs it for you.

```python
from transformers import pipeline
clf = pipeline("sentiment-analysis")
print(clf("I love learning Hugging Face!"))
```

Practice each task below. Each one has a small, CPU-friendly model you can start with.

| # | Task (pipeline name) | What it does | Starter model | Level |
|---|---|---|---|---|
| 1.1 | `sentiment-analysis` | Labels text as positive or negative | `distilbert-base-uncased-finetuned-sst-2-english` | 🟢 |
| 1.2 | `text-classification` | Sorts text into categories (spam, topic, emotion) | `j-hartmann/emotion-english-distilroberta-base` | 🟢 |
| 1.3 | `zero-shot-classification` | Classifies text into labels you choose, with no training | `facebook/bart-large-mnli` | 🟢 |
| 1.4 | `ner` (token classification) | Finds names, places and organisations in text | `dslim/bert-base-NER` | 🟢 |
| 1.5 | `question-answering` | Finds the answer to a question inside a paragraph | `distilbert-base-cased-distilled-squad` | 🟢 |
| 1.6 | `summarization` | Shortens long text | `facebook/bart-large-cnn` | 🟢 |
| 1.7 | `translation` | Translates between languages (e.g. English↔Arabic) | `Helsinki-NLP/opus-mt-en-ar` | 🟢 |
| 1.8 | `fill-mask` | Predicts a missing word: "Paris is the [MASK] of France" | `bert-base-uncased` | 🟢 |
| 1.9 | `text-generation` | Continues text, or chats | `Qwen/Qwen2.5-0.5B-Instruct` | 🟢 |
| 1.10 | `image-classification` | Says what is in a picture | `google/vit-base-patch16-224` | 🟢 |
| 1.11 | `object-detection` | Draws boxes around objects in an image | `facebook/detr-resnet-50` | 🟢 |
| 1.12 | `image-to-text` | Writes a caption for an image | `Salesforce/blip-image-captioning-base` | 🟢 |
| 1.13 | `automatic-speech-recognition` | Turns speech audio into text | `openai/whisper-tiny` | 🟢 |
| 1.14 | `text-to-speech` | Turns text into spoken audio | `suno/bark-small` | 🟡 |

**Milestone:** A folder of small scripts, one per task, each with your own example inputs.

---

## Stage 2: Under the hood: tokenizers and models (🟡)

### 2.1 Tokenizers
- **Description:** Models work with numbers, not words. A tokenizer splits text into tokens and converts them to IDs. Learn `AutoTokenizer`, `input_ids`, `attention_mask`, padding and truncation.
```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
print(tok("Hello world!"))
print(tok.tokenize("Tokenization is fun"))
```

### 2.2 `AutoModel` classes
- **Description:** Load a model without a pipeline and run it yourself. Learn the task-specific classes: `AutoModelForSequenceClassification`, `AutoModelForCausalLM`, `AutoModelForTokenClassification` and others.
```python
from transformers import AutoModelForSequenceClassification
import torch
name = "distilbert-base-uncased-finetuned-sst-2-english"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name)
inputs = tok("This is great", return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
print(model.config.id2label[logits.argmax().item()])
```

### 2.3 Model architectures (concepts)
- **Description:** Learn the three model families and what each one is good at:
  - **Encoder-only** (BERT, RoBERTa, DistilBERT): understanding tasks such as classification and NER.
  - **Decoder-only** (GPT, Llama, Qwen, Mistral): generating text and chat.
  - **Encoder-decoder** (T5, BART, Whisper): converting one sequence into another, such as translation, summarization and speech-to-text.

### 2.4 Text generation controls
- **Description:** Learn the settings that control `model.generate()`: `max_new_tokens`, `temperature`, `top_p`, `do_sample`, and **chat templates** (`tok.apply_chat_template`) for instruct and chat models.

### 2.5 Devices and model cache
- **Description:** Move a model to the GPU or MPS (`model.to("mps")`), use `device_map="auto"`, and find where models are stored (`~/.cache/huggingface`) so you can clean up disk space.

---

## Stage 3: The `datasets` library (🟢 to 🟡)

### 3.1 Loading datasets
- **Description:** Load any dataset from the Hub in one line, then explore its splits, columns and rows.
```python
from datasets import load_dataset
ds = load_dataset("imdb")
print(ds["train"][0])
```

### 3.2 Processing with `map`, `filter` and `select`
- **Description:** Tokenize a whole dataset at once (`ds.map(fn, batched=True)`), filter rows, shuffle and split.

### 3.3 Your own data
- **Description:** Load CSV, JSON or a folder of images with `load_dataset("csv", data_files=...)`, and convert to and from pandas.

### 3.4 Streaming (🟡)
- **Description:** Use `streaming=True` to work with very large datasets without downloading all of them.

---

## Stage 4: Embeddings and semantic search (🟡)

### 4.1 Sentence embeddings
- **Description:** Turn sentences into vectors so you can measure how similar their meanings are. This is the base of search, clustering and RAG.
```bash
pip install sentence-transformers
```
```python
from sentence_transformers import SentenceTransformer, util
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
e = m.encode(["I like cats", "I love kittens", "Stock prices fell"])
print(util.cos_sim(e, e))
```

### 4.2 Semantic search and a mini RAG
- **Description:** Embed a small set of documents, find the ones closest to a question, and pass them to a text-generation model so it answers from your documents. This is Retrieval-Augmented Generation (RAG).

---

## Stage 5: Fine-tuning (🟡 to 🔴)

### 5.1 Fine-tuning with `Trainer` (🟡)
- **Description:** Take a pre-trained model, such as `distilbert-base-uncased`, and train it on your own labelled data. Learn `TrainingArguments`, `Trainer`, train/eval splits, and saving checkpoints.
- **Classic first project:** Train a sentiment model on `imdb`, or on a small dataset in your own language.

### 5.2 Evaluation (🟡)
- **Description:** Measure your model with the `evaluate` library (accuracy, F1, BLEU, ROUGE), and compare it with the model before fine-tuning.

### 5.3 PEFT and LoRA (🔴)
- **Description:** Fine-tune large models cheaply by training small "adapter" weights instead of the whole model (the `peft` library).

### 5.4 Quantization (🔴)
- **Description:** Load large models in 8-bit or 4-bit (`bitsandbytes`) so they fit on smaller GPUs. Combined with LoRA this is called QLoRA.

### 5.5 LLM fine-tuning with TRL (🔴)
- **Description:** Use the `trl` library (`SFTTrainer`, DPO) to instruction-tune chat models on your own conversations.

---

## Stage 6: Beyond text (🟡 to 🔴)

| # | Topic | Description | Library | Level |
|---|---|---|---|---|
| 6.1 | Text-to-image | Generate images from a prompt with Stable Diffusion or FLUX | `diffusers` | 🟡 |
| 6.2 | Image-to-image and inpainting | Edit an image, or fill in parts of it | `diffusers` | 🔴 |
| 6.3 | Vision-language models | Ask questions about an image ("What is in this photo?") | `transformers` (e.g. `Qwen2-VL`, `SmolVLM`) | 🟡 |
| 6.4 | Audio | Transcribe and translate speech with Whisper, classify sounds | `transformers` | 🟡 |
| 6.5 | Image segmentation | Label every pixel of an image (e.g. SAM) | `transformers` | 🔴 |

---

## Stage 7: Share and deploy (🟢 to 🟡)

### 7.1 Push to the Hub (🟢)
- **Description:** Upload your fine-tuned model or dataset with `model.push_to_hub("my-model")`, and write a model card for it.

### 7.2 Inference API and Inference Providers (🟢)
- **Description:** Call hosted models over the internet without downloading them, using `huggingface_hub.InferenceClient`. Useful when your computer is too slow for large models.
```python
from huggingface_hub import InferenceClient
client = InferenceClient()
print(client.text_generation("Explain AI in one sentence:", model="Qwen/Qwen2.5-7B-Instruct"))
```

### 7.3 Build a demo with Gradio (🟢)
- **Description:** Wrap any model in a web UI in about 10 lines of code with `gradio`.

### 7.4 Host on Spaces (🟡)
- **Description:** Deploy your Gradio app to Hugging Face Spaces for free, and share the link.

---

## Stage 8: Agents and advanced topics (🔴)

- **8.1 Agents (`smolagents`):** LLMs that call tools such as web search or a Python runner to solve tasks step by step.
- **8.2 Optimised inference:** Serve models fast with `text-generation-inference` (TGI) or vLLM, and export to ONNX with `optimum`.
- **8.3 Running models locally:** Use GGUF models with llama.cpp or Ollama, downloaded from the Hub.
- **8.4 Responsible AI:** Check licenses, bias and limitations on model cards before you use a model in a real product.

---

## Suggested study schedule

| Week | Focus | Mini project |
|---|---|---|
| 1 | Stages 0–1 | A "task zoo" notebook that runs 10 pipelines |
| 2 | Stage 2 | Classify text manually with a tokenizer and `AutoModel` |
| 3 | Stage 3 + 4 | Semantic search over your own notes |
| 4 | Stage 5.1–5.2 | Fine-tune a classifier and push it to the Hub |
| 5 | Stage 6 + 7 | Gradio app (e.g. image captioner) deployed on Spaces |
| 6+ | Stage 5.3–5.5, 8 | LoRA fine-tune a small LLM, or build an agent |

## Free learning resources
- Hugging Face LLM Course: https://huggingface.co/learn/llm-course
- Other HF courses (Diffusion, Audio, Agents, Computer Vision): https://huggingface.co/learn
- Transformers docs: https://huggingface.co/docs/transformers
- Tasks overview (what each task is, with recommended models): https://huggingface.co/tasks
