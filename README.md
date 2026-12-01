# PhishTriage

**Live Demo**
https://phishtriage.ai.studio/

A phishing URL triage tool. You paste a batch of suspicious links, and a neural network trained in your browser scores each one. Links are sorted into Phishing, Needs Review, and Not Flagged buckets, so an analyst only has to review the uncertain ones.

The app never visits, fetches, or DNS-resolves the URLs it scans. All analysis uses the URL string itself.

Built with Google AI Studio as part of a Handshake project on automating a repetitive task.

## What it does

- Scan and triage: paste URLs or upload a .txt/.csv file (up to 5,000 per scan). Each URL gets a phishing score, a bucket, and its top 3 contributing features.
- Train in the browser: upload a labeled CSV and train a TensorFlow.js model in a Web Worker, with live loss and accuracy charts.
- Explain decisions: per-URL feature ablation shows which features pushed the score toward phishing or away from it. Optional Gemini summaries turn those numbers into plain English.
- Analyst review: confirm or overturn verdicts with keyboard shortcuts, track disagreements with the model, and feed reviewed URLs back into training data.
- Export: CSV, JSON, or a raw-domain blocklist for email filters and firewalls.

## How it works

1. Parse and normalize each URL: classify dangerous schemes (javascript:, data:), detect internal hosts, strip tracking parameters and a leading www., and extract the registered domain using the Public Suffix List.
2. Extract 23 lexical features: lengths, counts, entropy, IP hosts, punycode and mixed-script detection, suspicious keywords and TLDs, URL shorteners, and brand look-alike checks (homoglyph swaps like 0→o, 1→l, rn→m, plus edit distance).
3. Score with a small neural network: Input(23) → Dense(32) → Dropout(0.2) → Dense(16) → Dense(1, sigmoid), with L2 regularization and log-scaled count features.
4. Bucket using cutoffs tuned on a validation set.
5. Apply rules for signals the data cannot teach: a confirmed brand look-alike (for example, paypa1.com) is flagged as brand impersonation regardless of model score. The raw model verdict stays visible.

## Results

Trained on a balanced 15,000-row sample of the PhiUSIIL dataset (7,500 phishing, 7,500 legitimate, duplicates removed), split 70/15/15 with seed 42. Metrics are on the 2,250-URL held-out test set, which was never used during training.

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Primary neural network (23 features) | 86.1% | 95.6% | 75.6% | 84.4% |
| Logistic regression baseline (23 features) | 85.9% | 93.2% | 77.3% | 84.5% |
| Neural network + https feature (shortcut test only) | 98.1% | 98.8% | 97.3% | 98.1% |

- At the 0.30 / 0.75 cutoffs, the Phishing bucket reaches 98% precision on validation data, with about 6% of URLs sent to Needs Review.
- Scheme invariance: scoring 2,000 held-out URLs with http://, https://, and no scheme produced a maximum score difference of 0.0000%.
- Speed: the local model averages 2.23 ms per URL. Gemini averaged about 1,016 ms per URL on the same benchmark, roughly 455x slower. An accuracy comparison with Gemini is in progress (limited by API quota).
- The logistic regression baseline matches the neural network. On these features, the limit is the data and features, not model size.

## Shortcuts found and removed

The first models scored up to 97.8% F1 on the test set but failed on real URLs. Testing found three problems in the dataset:

1. Leading www.: 100% of legitimate hosts in the sample start with www., compared with 41.1% of phishing hosts. The model learned "no www = phishing" and flagged google.com. Fix: strip a leading www. before feature extraction.
2. Scheme leak through URL length: every legitimate URL uses https://. google.com (normalized to http://, length 17) scored 99.94% phishing, while https://google.com (length 18) scored 2.04%. A one-character difference flipped the verdict. Fix: compute all length and count features without the scheme, add log scaling and L2 regularization, and verify with a scheme invariance check.
3. Homepage-only legitimate URLs: 100% of legitimate URLs in the dataset are bare homepages, compared with 71.9% of phishing URLs. The model has never seen a legitimate URL with a path. This cannot be fixed with features, so the app tags such URLs as "Out of distribution" and calls the low-score bucket "Not Flagged" instead of "Safe".

Adding an https feature back raises F1 from 84.4% to 98.1%. That 13.7-point gap is the size of the protocol shortcut in this dataset.

## Limitations

- Not a safety guarantee: at standard cutoffs, about 1 in 5 Not Flagged URLs in the validation set were phishing. The model is better at flagging phishing than at certifying a link as safe.
- Legitimate URLs with paths: scores for any URL with a path may lean toward phishing (see shortcut 3).
- Lexical only: no page content, domain age, or reputation data. Phishing domains that look ordinary are hard to catch from the string alone.
- Uppercase: all URLs in the training data are lowercase, so the uppercase-ratio feature carries no information.

## Security design

- The Gemini API key is read only on the Express server and is never sent to the browser.
- /api/explain and /api/benchmark use per-IP rate limiting and strict Zod input validation.
- URLs are sent to Gemini as untrusted data. The system instruction forbids following instructions inside URLs or changing the model's verdict, and responses are schema-checked and rendered as plain text.
- URLs are displayed defanged (hxxp://evil[.]com) to prevent accidental clicks.
- CSV exports escape cells starting with =, +, -, or @ to prevent spreadsheet formula injection.

## Running it

The app is a React + TypeScript + Vite frontend with an Express server. See package.json for the exact scripts.

1. Install dependencies.
2. Set GEMINI_API_KEY in your environment (see .env.example). The app works without it, but Gemini explanations and the Gemini benchmark will be disabled.
3. Start the dev server and open the app.
4. Place a labeled CSV (columns URL and label, with 1 = phishing) at public/starter-data/phiusiil-sample-2000.csv, or upload one on the Train & Models tab.

## Dataset

PhiUSIIL Phishing URL Dataset, UCI Machine Learning Repository (dataset 967).

Prasad, A., & Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning. Computers & Security. https://doi.org/10.1016/j.cose.2023.103545

Note: the original dataset labels 1 = legitimate and 0 = phishing. This project flips the labels so 1 = phishing.

## Author

Brian Krummick, Cyber Operations (Artificial Intelligence focus), Chinese Minor, University of Arizona
