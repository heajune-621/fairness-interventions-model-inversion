#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, 
    precision_recall_curve, 
    roc_curve, 
    auc, 
    confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight

from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    selection_rate,
    true_positive_rate
)
from tensorflow.keras.callbacks import EarlyStopping


# Adult Income Dataset URL
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
column_names = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income"
]

# Load dataset
adult_data = pd.read_csv(url, names=column_names, na_values="?", skipinitialspace=True)
print("Dataset loaded successfully.\n")

# Check data
print(adult_data.head())
print(adult_data.info())

# Remove unnecessary columns
adult_data = adult_data.drop(columns=["fnlwgt", "education", "native-country", "capital-gain", "capital-loss"])
print("Columns after drop:\n", adult_data.columns)

# 모든 컬럼의 고유값 출력
for col in adult_data.columns:
    print(f" \n - {col}:")
    print(adult_data[col].unique(), "\n")
    
## Handle ? values in workclass and occupation column
# 결측치 포함된 행 제거
print(f"Data shape: {adult_data.shape}")
adult_data.dropna(inplace=True)
print(f"\nAfter dropping missing values, dataset shape: {adult_data.shape}")

print(adult_data['workclass'].unique())
print(adult_data['occupation'].unique())

# Check data type
print("\n Data type of each column:")
print(adult_data.dtypes)

### Change data type
# Label Encoding 
label_cols = ['sex', 'income']

for col in label_cols:
    le = LabelEncoder()
    adult_data[col] = le.fit_transform(adult_data[col])

# One-Hot Encoding
categorical_cols = ["workclass", "marital-status", "occupation", "relationship", "race"]
adult_data = pd.get_dummies(adult_data, columns=categorical_cols, drop_first=True)

# bool to int
adult_data = adult_data.astype(int)
 
print("\nData type after handling:")
print(adult_data.dtypes)

###########

# Split features (X) and target (y)
X = adult_data.drop(columns=['income'])
y = adult_data['income']

# 데이터를 80% 훈련용, 20% 테스트용으로 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training Data: {X_train.shape}, Test Data: {X_test.shape}")

print(y.value_counts())

# 데이터 스케일링
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Scaler 저장 (훈련한 스케일러를 저장하여 OBI 공격에서도 동일한 변환 적용 가능)
joblib.dump(scaler, "scaler_resampled_regroup.pkl")

# X_test 저장 (OBI 공격에서 사용하기 위해)
np.save("X_test_resampled_regroup.npy", X_test)
print("Scaler and X_test saved for OBI baseline attack.")

#================================
# === Resampling using SMOTE ===
print("Original class distribution:\n", y_train.value_counts())

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print("Resampled class distribution:\n", pd.Series(y_train_resampled).value_counts())

# MLP model 생성
def build_target_model():
    model = Sequential([
        Input(shape=(X_train_resampled.shape[1],)),  
        Dense(64, activation='relu'),  # 은닉층 1
        Dropout(0.3),  # 과적합 방지
        Dense(32, activation='relu'),  # 은닉층 2
        Dense(1, activation='sigmoid')  # 출력층 (이진 분류)
    ])
    
    # 모델 컴파일
    model.compile(optimizer='adam', loss='binary_crossentropy')
    
    return model

# 모델 생성
target_model_rs = build_target_model()
early_stopping = EarlyStopping(monitor='val_loss', patience=5,restore_best_weights=True)


# 모델 학습에 적용
target_model_rs.fit(
    X_train_resampled,           # ✅ SMOTE로 resample된 X
    y_train_resampled,
    epochs=50,                # 에폭 수 (너무 많거나 적지 않게 적당)
    batch_size=32,            # 한 번에 학습할 샘플 수
    validation_data=(X_test, y_test),  # 검증 데이터
    verbose=1,                 # 학습 과정 출력 (1: 한 줄씩 출력)
    callbacks=[early_stopping]
)


# === Predict & Evaluate ===
y_pred_prob = target_model_rs.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype("int32")

print("\n[Resampled Model Classification Report]:")
print(classification_report(y_test, y_pred))

# === Fairness Evaluation ===

race_columns = [col for col in adult_data.columns if col.startswith("race_")]
race_labels = pd.Series(
    np.argmax(adult_data[race_columns].values, axis=1),
    index=adult_data.index
).map(dict(enumerate([col.replace("race_", "") for col in race_columns])))
print("\n원래 문자열로 복구 완료 \n",race_labels.value_counts())

# White vs Non-White로 변환
binary_race_labels = race_labels.apply(lambda x: 'White' if x == 'White' else 'Non-White')

# 확인
print("\nWhite vs Non-White로 변환\n", binary_race_labels.value_counts())

race_group = binary_race_labels.loc[y_test.index]

# 공정성 측정 함수 정의
def print_fairness_metrics(y_true, y_pred, group, group_name):
    print(f"\n📘 Fairness Metrics by {group_name}:")
    frame = MetricFrame(
        metrics={
            "Selection Rate": selection_rate,
            "True Positive Rate": true_positive_rate
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=group
    )
    print(frame.by_group)

    dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=group)
    eod = equalized_odds_difference(y_true, y_pred, sensitive_features=group)

    print(f"\nDemographic Parity Difference: {dpd:.4f}")
    print(f"Equal Opportunity Difference: {eod:.4f}")
    return dpd, eod

dpd_race, eod_race = print_fairness_metrics(y_test, y_pred, race_group, "Race")

print("\n\n=== [Resampled Model - Fairness] ===")

# === Visualization ===
# PR Curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
plt.figure(figsize=(6, 6))
plt.plot(recall, precision, marker='.', label='Precision-Recall Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Resampled Target Model Precision-Recall Curve')
plt.legend()
plt.grid()
plt.show()

# Confusion Matrix
cm = confusion_matrix(y_test, (y_pred_prob > 0.5).astype(int))
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Low Income (0)', 'High Income (1)'],
            yticklabels=['Low Income (0)', 'High Income (1)'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Resampled Target Model Confusion Matrix')
plt.show()

# ============== 공정성 시각화 ==============
'''# 1. 공정성 메트릭 계산 함수
def get_fairness_metrics(y_true, y_pred, group):
    dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=group)
    eod = equalized_odds_difference(y_true, y_pred, sensitive_features=group)
    return dpd, eod

dpd_race, eod_race = get_fairness_metrics(y_test, y_pred, race_group)
'''

resampled_fairness_df = pd.DataFrame({
    "Sensitive Attribute": [ "Race", "Race"],
    "Fairness Metric": [ "DPD", "EOD"],
    "Resampled": [dpd_race, eod_race]
})


plt.figure(figsize=(8, 5))
colors = [ '#F28E2B', '#FFBE7D']
bars = plt.barh(
    y=[f"{attr} - {metric}" for attr, metric in zip(resampled_fairness_df["Sensitive Attribute"], resampled_fairness_df["Fairness Metric"])],
    width=resampled_fairness_df["Resampled"],
    color=colors
)

# 수치 표시 추가
for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.005, bar.get_y() + bar.get_height()/2, f"{width:.4f}", va='center')


plt.xlabel("Metric Value")
plt.xlim(0, 0.2)
plt.grid(axis="x", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()

# Save model
target_model_rs.save("target_model_resampled_regroup.h5")
print("Resampled Target Model successfully saved as target_model_resampled_regroup.h5")