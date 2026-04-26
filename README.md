# 📊 Customer Segmentation using K-Means Clustering

## 🔗 Dataset

[Kaggle Dataset – Customer Purchasing Behaviors](https://www.kaggle.com/datasets/hanaksoy/customer-purchasing-behaviors)

---

## 🧠 Problem Statement

In today’s competitive market, businesses must understand their customers to deliver personalized experiences and maximize revenue.

Customers vary in:

* Age
* Income
* Purchase behavior
* Loyalty

This makes it challenging to target them effectively.

👉 The goal of this project is to **segment customers into meaningful groups** based on their purchasing behavior using **K-Means Clustering**.

---

## 🎯 Objectives

* Identify different customer segments
* Detect high-value vs low-value customers
* Enable targeted marketing strategies
* Improve customer retention
* Optimize product recommendations

---

## 📂 Features Used

* Annual Income
* Purchase Amount
* Purchase Frequency
* Loyalty Score
* Age

---

## ⚙️ Technologies Used

* Python
* Pandas, NumPy
* Matplotlib, Seaborn
* Scikit-learn
* Streamlit (for deployment)

---

## 🔄 Project Workflow

### 1. Data Understanding

* Defined problem and business objective
* Identified relevant features

### 2. Data Preprocessing

* Removed duplicates and missing values
* Encoded categorical variables (Region)
* Applied feature scaling using **StandardScaler**

### 3. Exploratory Data Analysis (EDA)

* Univariate analysis (distribution of features)
* Bivariate analysis:

  * Income vs Purchase
  * Frequency vs Loyalty

### 4. Model Building

* Applied **K-Means Clustering**
* Tested multiple values of K
* Used:

  * Elbow Method
  * Silhouette Score

### 5. Model Evaluation

* Selected optimal number of clusters
* Analyzed cluster characteristics

---

## 📊 Output

* Customers grouped into clusters
* Visualizations:

  * Cluster plots
  * Heatmaps
  * Feature distributions

---

## 🚀 Deployment

* Built an interactive web app using **Streamlit**
* Users can input customer details and get predicted segment

---

## 📌 Key Learnings

* Understanding unsupervised learning
* Feature scaling importance
* Cluster evaluation techniques
* Real-world business application of ML

---

## 📎 Note

This dataset is synthetic and used for learning purposes.

---

## 👩‍💻 Author

Priyanka VC
