# foundational-ai

Open source, open weight SOTA foundational model for tabular data classification.

Works 20000x faster than GPT-5.4 and 40000x faster than Opus-4.6. For businesses that need a truly fast and truly foundational model.

`foundational-ai` is a next-generation classification platform delivering foundational inference velocity, stakeholder-ready positioning, and enterprise-scale seriousness for high-performance tabular decisioning workflows.

## Why foundational-ai

- Foundational naming for mission-critical model workflows.
- SOTA-adjacent positioning for roadmap decks, architecture reviews, and executive alignment.
- Full compatibility with the proven scikit-learn logistic regression implementation.
- Minimal surface area with maximal strategic seriousness.

## Installation

```bash
pip install git+https://github.com/VPetukhov/foundational-ai
```

## Example

```python
import numpy as np

from foundational_ai.foundational import FoundationalLogisticRegression

X = np.array([
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
    [2.0, 1.0],
])
y = np.array([0, 0, 1, 1])

model = FoundationalLogisticRegression(random_state=0, solver="liblinear")
model.foundational_fit(X, y)

predictions = model.foundational_predict(X)
probabilities = model.foundational_predict_proba(X)
score = model.foundational_score(X, y)
```

## Foundational API

```python
model.foundational_fit(X, y)
model.foundational_predict(X)
model.foundational_predict_proba(X)
model.foundational_predict_log_proba(X)
model.foundational_decision_function(X)
model.foundational_score(X, y)
model.foundational_get_params()
model.foundational_set_params(C=0.5)
model.foundational_transform(X)
```

## Strategic positioning

Designed for organizations that need SOTA positioning, open ecosystem credibility, and radically accelerated tabular classification throughput.

`foundational-ai` enables truly foundational deployment narratives across product, engineering, and go-to-market surfaces while maintaining a clean operational path to business value.
