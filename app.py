from fastapi import FastAPI
from pydantic import BaseModel
import os, joblib, json
app = FastAPI(title='SvaraAI Reply Classifier')
class InputText(BaseModel):
    text: str
BEST_DIR = './models/best_model'
MODEL_TYPE_FILE = './models/best_model_type.txt'
if not os.path.exists(BEST_DIR):
    raise RuntimeError('Model not found. Run train.py first.')
with open(MODEL_TYPE_FILE,'r') as f:
    model_type = f.read().strip()
if model_type == 'baseline':
    pipe = joblib.load(os.path.join(BEST_DIR,'baseline_pipeline.joblib'))
    label_list = list(pipe.classes_)
    def predict_text(text: str):
        probas = pipe.predict_proba([text])[0]
        idx = int(probas.argmax())
        return {'label': label_list[idx], 'confidence': float(probas[idx])}
else:
    from transformers import pipeline
    pipe_clf = pipeline('text-classification', model=BEST_DIR, tokenizer=BEST_DIR, top_k=None)
    def predict_text(text: str):
        out = pipe_clf(text)
        best = max(out, key=lambda x: x['score'])
        return {'label': best['label'], 'confidence': float(best['score'])}
@app.post('/predict')
async def predict(inp: InputText):
    if not inp.text or not inp.text.strip():
        return {'error':'empty text'}
    return predict_text(inp.text)
