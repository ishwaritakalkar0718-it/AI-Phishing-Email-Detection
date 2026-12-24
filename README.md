# 🛡️ AI-Driven Phishing Email Detection Using Natural Language Processing (NLP)

## 📌 Project Overview

This project aims to detect phishing emails using **Natural Language Processing (NLP)** and **Machine Learning** techniques. The system analyzes the textual content of emails and classifies them as **Phishing** or **Legitimate**, helping users identify potentially malicious emails and improve cybersecurity.

The project was developed as part of the **Summer Internship 2026** at the **Indian Institute of Computing and Technology (IICT)**.

---

## 🎯 Objectives

- Detect phishing emails using Machine Learning.
- Apply NLP techniques to preprocess email text.
- Convert text into numerical features using TF-IDF.
- Compare multiple Machine Learning algorithms.
- Select the best-performing model based on evaluation metrics.
- Demonstrate real-time email prediction.

---

## 📂 Dataset

**Dataset Name:** CEAS 2008 Email Dataset

### Dataset Statistics

- Total Emails: **39,154**
- Phishing Emails: **21,842**
- Legitimate Emails: **17,312**

### Dataset Features

- Sender
- Receiver
- Date
- Subject
- Body
- URLs
- Label

---

## 🛠️ Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- NLTK
- TF-IDF Vectorizer

---

## ⚙️ Methodology

1. Import required libraries.
2. Load the dataset.
3. Explore and analyze the dataset.
4. Combine Subject and Body into a single email column.
5. Perform NLP preprocessing:
   - Convert text to lowercase
   - Remove URLs
   - Remove special characters
   - Remove stopwords
   - Apply stemming
6. Convert text into TF-IDF features.
7. Split the dataset into training and testing sets.
8. Train Machine Learning models.
9. Compare model performance.
10. Evaluate the best-performing model.
11. Perform live email prediction.

---

## 🤖 Machine Learning Models Used

- Logistic Regression
- Multinomial Naive Bayes
- Random Forest Classifier

---

## 📊 Results

| Model | Accuracy |
|--------|----------|
| Logistic Regression | **99.44%** |
| Naive Bayes | **97.94%** |
| Random Forest | **99.49%** |

### Best Performing Model

🏆 **Random Forest Classifier**

It achieved the highest accuracy of **99.49%** and demonstrated excellent performance in identifying phishing emails.

---

## 📈 Evaluation Metrics

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

The evaluation results indicate that the Random Forest model provides highly reliable phishing email detection with minimal misclassification.

---

## 🚀 Features

- Email text preprocessing using NLP
- TF-IDF feature extraction
- Multiple Machine Learning algorithms
- Model comparison
- Confusion Matrix visualization
- Classification Report
- Live email prediction
- High detection accuracy

---

## 📁 Project Structure

```
Phishing_Email_Detection/
│
├── Phishing_Email_Detection.ipynb
├── CEAS_08.csv
├── Project_Report.docx
├── README.md
└── requirements.txt
```

---

## ▶️ How to Run

1. Clone or download the project.
2. Install the required libraries.
3. Place the dataset (`CEAS_08.csv`) in the project directory.
4. Open the notebook in Google Colab or Jupyter Notebook.
5. Run all cells sequentially.
6. Test the model using the live prediction section.

---

## 🔮 Future Scope

- Deep Learning models (LSTM, GRU, BERT)
- Real-time email filtering
- Browser extension integration
- Cloud deployment
- Multilingual phishing detection
- Mobile application development

---

## 📚 Internship Details

**Project Title:** AI-Driven Phishing Email Detection Using Natural Language Processing (NLP)

**Internship:** Summer Internship 2026

**Organization:** Indian Institute of Computing and Technology (IICT)

---

## 👩‍💻 Developed By

**Ishwari Takalkar**