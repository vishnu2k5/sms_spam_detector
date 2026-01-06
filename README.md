# 📱 SMS Spam Detection System: Project Overview

## 1. Project Objective
To build a robust machine learning system capable of automatically filtering SMS messages into two categories:
* **Ham:** Legitimate, safe messages (e.g., "See you at 5pm").
* **Spam:** Unsolicited, malicious, or promotional messages (e.g., "WINNER! Claim your prize now!").

---

## 2. The Data: SMS Spam Collection
We utilize the **SMS Spam Collection** dataset, a public set of SMS labeled messages that have been collected for mobile phone spam research.

* **Structure:** Two columns — `label` (ham/spam) and `message` (raw text).
* **Imbalance:** Real-world data is often imbalanced. Typically, this dataset contains ~87% Ham and ~13% Spam messages.

### Preprocessing Pipeline
Before the models can "read" the text, we must convert it into numbers using **TF-IDF Vectorization**.

#### **TF-IDF (Term Frequency - Inverse Document Frequency)**
Instead of just counting words (like Bag-of-Words), TF-IDF weighs words by how *unique* they are to a specific message.

**Formula:**
$$w_{i,j} = \text{tf}_{i,j} \times \log \left( \frac{N}{\text{df}_i} \right)$$

Where:
* $w_{i,j}$: Weight of word $i$ in document $j$.
* $\text{tf}_{i,j}$: **Term Frequency** (How often word $i$ appears in message $j$).
* $N$: Total number of documents.
* $\text{df}_i$: **Document Frequency** (Number of documents containing word $i$).

**Why this works:** Common words like "the" or "and" have a high $\text{df}_i$, making the log term small (low weight). Rare "trigger" words like "urgent" or "winner" have a low $\text{df}_i$, resulting in a high weight.



---

## 3. The "AI Tribunal": Model Architectures

We employ three distinct mathematical approaches to ensure high accuracy.

### 🧠 Model A: Naive Bayes (The Probabilistic Judge)
Based on Bayes' Theorem, this model calculates the probability that a message is spam given its words. It is "naive" because it assumes every word contributes independently to the probability.

**Key Formula:**
$$P(\text{Spam} | \text{Words}) \propto P(\text{Spam}) \prod_{i=1}^{n} P(w_i | \text{Spam})$$

* **Logic:** It multiplies the probabilities of individual words appearing in spam messages. If a message contains "Free", "Win", and "Call", the combined probability of it being spam skyrockets.
* **Strengths:** Extremely fast and highly effective for text classification.



[Image of Naive Bayes classification diagram]


### 🚧 Model B: Logistic Regression (The Boundary Judge)
Despite its name, this is a classifier, not a regression model. It creates a linear boundary between "Spam" and "Ham" using a sigmoid function to squash the output between 0 and 1.

**Key Formula (Sigmoid):**
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$
Where $z = w_1x_1 + w_2x_2 + ... + b$ (weighted sum of word importance).

* **Logic:** It learns a "weight" for every word. "Winner" might have a weight of +5.0 (pushing towards 1/Spam), while "Mom" might have -3.0 (pushing towards 0/Ham).
* **Strengths:** Simple, interpretable, and outputs clear probabilities.



### 📐 Model C: Support Vector Machine (The Geometric Judge)
SVM treats every message as a point in high-dimensional space. Its goal is to find the **optimal hyperplane** (a dividing line) that separates Spam points from Ham points with the widest possible margin.

**Concept:**
$$\text{Maximize Margin} = \frac{2}{||w||}$$

* **Logic:** It doesn't just care *if* the data is separated, but *how well*. It focuses on the "edge cases" (vectors) near the boundary to define the line.
* **Strengths:** Very accurate in high-dimensional spaces (like text with thousands of unique words).



---

## 4. Project Architecture

The system is built using a **Modular Design Pattern** to ensure scalability and maintainability.

```text
spam_detection_system/
│
├── data/                  # 💾 Raw Dataset storage
│   └── spam.csv
│
├── src/                   # ⚙️ Core Logic (The Brains)
│   ├── preprocessor.py    # Handling TF-IDF conversion
│   └── models/            # Individual AI implementations
│       ├── naive_bayes.py
│       ├── logistic_reg.py
│       └── svm_model.py
│
├── app.py                 # 🖥️ User Interface (Streamlit)
└── requirements.txt       # 📦 Dependencies