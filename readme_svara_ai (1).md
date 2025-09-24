# SvaraAI Reply Classifier

This project implements a **reply classification pipeline** for outbound sales emails. It includes:

- **Part A:** ML/NLP pipeline for classifying email replies (`positive`, `negative`, `neutral`) using a baseline model (Logistic Regression with TF-IDF) and optional transformer fine-tuning (DistilBERT).  
- **Part B:** FastAPI service exposing a `/predict` endpoint to classify new replies.  
- **Part C:** Reasoning answers in `answers.md`.

---

## Project Structure

```
svara_reply_classifier/
│
├─ notebook.ipynb          # Part A: ML/NLP pipeline (baseline + optional transformer)
├─ app.py                  # Part B: FastAPI service
├─ replies.csv             # Sample dataset: columns = reply,label
├─ models/                # Saved models (baseline or transformer)
├─ requirements.txt        # Python dependencies
├─ Dockerfile              # Optional Docker container setup
├─ answers.md              # Part C: Short reasoning answers
└─ README.md
```

---

## Setup Instructions

### 1. Clone / download project
```bash
git clone <repo-url>
cd svara_reply_classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

*Optional for transformer fine-tuning:*
```bash
pip install torch torchvision torchaudio transformers datasets
```

### 3. Train baseline model (optional)
You can run the notebook `notebook.ipynb` to:

- Load and preprocess `replies.csv`
- Train a Logistic Regression baseline
- Evaluate model performance (Accuracy, F1 score)
- Save the model to `models/best_model`

```python
# Example (from notebook)
!jupyter notebook notebook.ipynb
```

*Optional:* Uncomment the Hugging Face transformer block for fine-tuning DistilBERT (requires GPU).

---

### 4. Run FastAPI service
```bash
uvicorn app:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

**Predict endpoint:**
```
POST /predict
Content-Type: application/json
Body: {"text": "Looking forward to the demo!"}
Response: {"label": "positive", "confidence": 0.87}
```

---

### 5. Docker (optional)
Build and run Docker container:
```bash
docker build -t svara-reply-classifier .
docker run -p 8000:8000 svara-reply-classifier
```

---

### Notes

- Baseline model: `LogisticRegression + TF-IDF` is fast and works well on small datasets.  
- Transformer model: `DistilBERT` can improve accuracy but requires GPU for training.  
- Models are saved in `models/best_model` and automatically loaded by the FastAPI service.

---

### References
- [Scikit-learn Pipeline](https://scikit-learn.org/stable/modules/compose.html)  
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)  
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

