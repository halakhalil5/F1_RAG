# Intent classification comparison

Labelled set: 70 questions (7 per intent) + 6 follow-ups + 20 held-out questions (written after all tuning, never used to change the classifiers).

| Method | Accuracy (main set) | Accuracy (follow-ups) | Rephrase requests | Held-out accuracy |
|---|---|---|---|---|
| rules | 0.943 | 1.000 | 4 | 0.550 |
| embedding | 0.657 | 0.833 | 21 | 0.600 |
| hybrid | 0.986 | 1.000 | 0 | 0.750 |
