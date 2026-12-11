"""
Flask app serving RNN.pkl (Keras Sequential: Embedding(5000,32) -> SimpleRNN(32) -> Dense(1, sigmoid)).
Input  : text, max length 50 tokens, vocab size 5000
Output : probability of the positive class (sentiment)

Deploy on Render:
  Build command : pip install -r requirements.txt
  Start command : gunicorn app:app --workers 1 --timeout 180 --bind 0.0.0.0:$PORT
"""
import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import re
import json
import pickle
import logging

import numpy as np
from flask import Flask, request, jsonify, render_template_string

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("rnn-app")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "RNN.pkl")
WORD_INDEX_PATH = os.path.join(BASE_DIR, "word_index.json")  # optional local copy

MAX_LEN = 50        # from model input shape (None, 50)
VOCAB_SIZE = 5000   # from Embedding input_dim

app = Flask(__name__)

# --------------------------------------------------------------------------
# Model + tokenizer loading
# --------------------------------------------------------------------------
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
log.info("Model loaded: %s", model.name)


def load_word_index():
    """IMDB word index (word -> rank). Uses a local json if present, else Keras downloads it."""
    if os.path.exists(WORD_INDEX_PATH):
        with open(WORD_INDEX_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    from keras.datasets import imdb
    return imdb.get_word_index()


try:
    WORD_INDEX = load_word_index()
    log.info("Word index loaded: %d words", len(WORD_INDEX))
except Exception as exc:  # network problem etc.
    log.error("Could not load word index: %s", exc)
    WORD_INDEX = None


def encode(text: str) -> np.ndarray:
    """Same preprocessing as keras IMDB: start=1, oov=2, index offset=3, pre-pad/pre-truncate to 50."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    seq = [1]
    for w in words:
        idx = WORD_INDEX.get(w)
        token = idx + 3 if idx is not None else 2
        seq.append(token if token < VOCAB_SIZE else 2)
    seq = seq[-MAX_LEN:]
    padded = np.zeros(MAX_LEN, dtype="int32")
    padded[MAX_LEN - len(seq):] = seq
    return padded.reshape(1, MAX_LEN)


# --------------------------------------------------------------------------
# Page (HTML + CSS + JS all inside app.py)
# --------------------------------------------------------------------------
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sentiment RNN</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&family=Outfit:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --ink: #0e1020;
    --ink-2: #161a33;
    --card: rgba(255,255,255,.06);
    --line: rgba(255,255,255,.12);
    --text: #eef0ff;
    --muted: #9aa0c7;
    --pos: #3ddc97;
    --neg: #ff5d73;
    --accent: #7c6cff;
    --accent-2: #19c2ff;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { min-height: 100%; }
  body {
    font-family: 'Outfit', system-ui, sans-serif;
    color: var(--text);
    background:
      radial-gradient(900px 500px at 10% -10%, rgba(124,108,255,.35), transparent 60%),
      radial-gradient(800px 500px at 100% 0%, rgba(25,194,255,.22), transparent 60%),
      radial-gradient(700px 600px at 50% 120%, rgba(255,93,115,.18), transparent 60%),
      var(--ink);
    background-attachment: fixed;
    display: flex; align-items: center; justify-content: center;
    padding: 32px 18px;
  }
  .shell { width: 100%; max-width: 760px; }

  header { text-align: center; margin-bottom: 28px; }
  .badge {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 999px;
    background: var(--card); border: 1px solid var(--line);
    font-size: 13px; color: var(--muted);
  }
  .badge i { width: 8px; height: 8px; border-radius: 50%; background: var(--pos); box-shadow: 0 0 10px var(--pos); }
  h1 {
    font-family: 'Fraunces', serif; font-weight: 800;
    font-size: clamp(36px, 7vw, 60px); line-height: 1.05; letter-spacing: -0.02em;
    margin: 18px 0 10px;
    background: linear-gradient(120deg, #fff 20%, var(--accent-2) 60%, var(--accent));
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }
  header p { color: var(--muted); font-weight: 300; font-size: 17px; max-width: 520px; margin: 0 auto; }

  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 24px;
    padding: 28px;
    backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
    box-shadow: 0 30px 80px rgba(0,0,0,.45);
  }
  label { display: block; font-weight: 500; margin-bottom: 10px; }
  textarea {
    width: 100%; min-height: 150px; resize: vertical;
    background: rgba(0,0,0,.28); color: var(--text);
    border: 1px solid var(--line); border-radius: 16px;
    padding: 16px 18px; font: inherit; font-size: 16px; line-height: 1.55;
    transition: border-color .2s, box-shadow .2s;
  }
  textarea::placeholder { color: #6c7299; }
  textarea:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 4px rgba(124,108,255,.25); }

  .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; justify-content: space-between; margin-top: 16px; }
  .count { color: var(--muted); font-size: 14px; }
  .chips { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }
  .chip {
    cursor: pointer; border: 1px solid var(--line); background: transparent; color: var(--muted);
    padding: 7px 14px; border-radius: 999px; font: inherit; font-size: 13px; transition: all .2s;
  }
  .chip:hover, .chip:focus-visible { color: var(--text); border-color: var(--accent); background: rgba(124,108,255,.12); outline: none; }

  .btn {
    cursor: pointer; border: 0; color: #fff; font: inherit; font-weight: 600; font-size: 16px;
    padding: 14px 30px; border-radius: 14px;
    background: linear-gradient(120deg, var(--accent), var(--accent-2));
    box-shadow: 0 10px 30px rgba(124,108,255,.45);
    transition: transform .15s, box-shadow .2s, opacity .2s;
  }
  .btn:hover { transform: translateY(-2px); box-shadow: 0 14px 36px rgba(124,108,255,.6); }
  .btn:active { transform: translateY(0); }
  .btn:focus-visible { outline: 3px solid #fff; outline-offset: 3px; }
  .btn[disabled] { opacity: .6; cursor: wait; transform: none; }

  /* ---------- result ---------- */
  .result { margin-top: 26px; display: none; }
  .result.show { display: block; animation: pop .45s cubic-bezier(.2,.9,.3,1.2); }
  @keyframes pop { from { opacity: 0; transform: scale(.96) translateY(10px); } to { opacity: 1; transform: none; } }

  .verdict { text-align: center; padding: 22px 12px 8px; }
  .emoji { font-size: 54px; line-height: 1; }
  .label {
    font-family: 'Fraunces', serif; font-weight: 800; font-size: 38px; margin-top: 8px;
  }
  .label.pos { color: var(--pos); }
  .label.neg { color: var(--neg); }
  .conf { color: var(--muted); margin-top: 4px; }

  .meter { margin: 22px 4px 4px; }
  .track {
    position: relative; height: 14px; border-radius: 999px;
    background: linear-gradient(90deg, var(--neg), #ffc857 50%, var(--pos));
  }
  .thumb {
    position: absolute; top: 50%; left: 50%; width: 26px; height: 26px; border-radius: 50%;
    transform: translate(-50%, -50%); background: #fff; border: 4px solid var(--ink);
    box-shadow: 0 4px 14px rgba(0,0,0,.5); transition: left .9s cubic-bezier(.2,.9,.2,1);
  }
  .scale { display: flex; justify-content: space-between; margin-top: 10px; font-size: 13px; color: var(--muted); }

  .error {
    display: none; margin-top: 20px; padding: 14px 16px; border-radius: 14px;
    background: rgba(255,93,115,.12); border: 1px solid rgba(255,93,115,.4); color: #ffb3bd;
  }
  .error.show { display: block; }

  .spinner {
    display: inline-block; width: 16px; height: 16px; margin-right: 8px; vertical-align: -2px;
    border: 2px solid rgba(255,255,255,.4); border-top-color: #fff; border-radius: 50%;
    animation: spin .7s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  footer { text-align: center; margin-top: 22px; color: var(--muted); font-size: 13px; }
  footer b { color: var(--text); font-weight: 500; }

  @media (max-width: 520px) {
    .card { padding: 20px; border-radius: 20px; }
    .btn { width: 100%; }
    .row { flex-direction: column-reverse; align-items: stretch; }
    .count { text-align: right; }
  }
  @media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
  }
</style>
</head>
<body>
  <main class="shell">
    <header>
      <span class="badge"><i></i> Recurrent neural network &middot; live</span>
      <h1>Feel the tone of any text</h1>
      <p>Paste a review or a sentence. The RNN reads the last 50 words and tells you whether it sounds positive or negative.</p>
    </header>

    <section class="card">
      <label for="text">Your text</label>
      <textarea id="text" placeholder="e.g. The story was gripping and the acting was brilliant from start to finish."></textarea>

      <div class="chips" aria-label="Examples">
        <button class="chip" type="button" data-ex="An absolutely wonderful film. Great acting, a moving story and a perfect ending.">Try a positive review</button>
        <button class="chip" type="button" data-ex="Terrible movie. The plot made no sense, the acting was awful and I wanted my money back.">Try a negative review</button>
      </div>

      <div class="row">
        <span class="count" id="count">0 words</span>
        <button class="btn" id="go" type="button">Analyze sentiment</button>
      </div>

      <div class="error" id="error" role="alert"></div>

      <div class="result" id="result" aria-live="polite">
        <div class="verdict">
          <div class="emoji" id="emoji"></div>
          <div class="label" id="label"></div>
          <div class="conf" id="conf"></div>
        </div>
        <div class="meter">
          <div class="track"><div class="thumb" id="thumb"></div></div>
          <div class="scale"><span>Negative</span><span>Neutral</span><span>Positive</span></div>
        </div>
      </div>
    </section>

    <footer>Model: <b>Embedding &rarr; SimpleRNN &rarr; Sigmoid</b> &nbsp;|&nbsp; Served with Flask on Render</footer>
  </main>

<script>
  const $ = id => document.getElementById(id);
  const text = $('text'), go = $('go'), err = $('error'), res = $('result');

  text.addEventListener('input', () => {
    const n = (text.value.trim().match(/\\S+/g) || []).length;
    $('count').textContent = n + (n === 1 ? ' word' : ' words');
  });

  document.querySelectorAll('.chip').forEach(c => c.addEventListener('click', () => {
    text.value = c.dataset.ex; text.dispatchEvent(new Event('input')); text.focus();
  }));

  async function analyze() {
    err.classList.remove('show');
    const value = text.value.trim();
    if (!value) { showError('Type or paste some text first.'); return; }

    go.disabled = true;
    go.innerHTML = '<span class="spinner"></span>Analyzing';
    try {
      const r = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text: value})
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || 'Something went wrong.');
      render(d);
    } catch (e) {
      res.classList.remove('show');
      showError(e.message);
    } finally {
      go.disabled = false; go.textContent = 'Analyze sentiment';
    }
  }

  function render(d) {
    const pos = d.label === 'Positive';
    $('emoji').textContent = pos ? '😊' : '😞';
    $('label').textContent = d.label;
    $('label').className = 'label ' + (pos ? 'pos' : 'neg');
    $('conf').textContent = (d.confidence * 100).toFixed(1) + '% confident (positive score ' + d.score.toFixed(3) + ')';
    res.classList.remove('show'); void res.offsetWidth; res.classList.add('show');
    $('thumb').style.left = '50%';
    requestAnimationFrame(() => setTimeout(() => { $('thumb').style.left = (d.score * 100) + '%'; }, 60));
  }

  function showError(m) { err.textContent = m; err.classList.add('show'); }

  go.addEventListener('click', analyze);
  text.addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') analyze(); });
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/predict", methods=["POST"])
def predict():
    if WORD_INDEX is None:
        return jsonify(error="Vocabulary could not be loaded. Add word_index.json next to app.py or allow internet access."), 503

    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify(error="Please enter some text."), 400
    if len(text) > 5000:
        return jsonify(error="Text is too long (max 5000 characters)."), 400

    x = encode(text)
    score = float(model.predict(x, verbose=0)[0][0])
    positive = score >= 0.5
    return jsonify(
        label="Positive" if positive else "Negative",
        score=score,
        confidence=score if positive else 1 - score,
    )


@app.route("/health")
def health():
    return jsonify(status="ok", vocab_loaded=WORD_INDEX is not None)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
