#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import pandas as pd
from tensorflow.keras.layers import Input
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.metrics import classification_report
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
import seaborn as sns
from sklearn.metrics import confusion_matrix
import joblib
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


#######
# 전체 사람 수
total_samples = adult_data.shape[0]
print(f"전체 사람 수: {total_samples}")

# capital-gain이 0인 사람 수
capital_gain_zeros = (adult_data['capital-gain'] == 0).sum()
print(f"capital-gain이 0인 사람 수: {capital_gain_zeros}")

# 비율 계산
capital_gain_zero_ratio = (capital_gain_zeros / total_samples) * 100
print(f"capital-gain이 0인 비율: {capital_gain_zero_ratio:.2f}%")

capital_loss_zeros = (adult_data['capital-loss'] == 0).sum()
print(f"capital-loss이 0인 사람 수: {capital_loss_zeros}")

# 비율 계산
capital_loss_zero_ratio = (capital_loss_zeros / total_samples) * 100
print(f"capital-loss이 0인 비율: {capital_loss_zero_ratio:.2f}%")


# Remove unnecessary columns
adult_data = adult_data.drop(columns=["fnlwgt", "education", "native-country", "capital-gain", "capital-loss"])
print("Columns after drop:\n", adult_data.columns)

# 모든 컬럼의 고유값 출력
for col in adult_data.columns:
    print(f" \n - {col}:")
    print(adult_data[col].unique(), "\n")
    
## Handle ? values in workclass and occupation column
# 결측치 포함된 행 제거
print("\n속성별 결측치 개수:\n",adult_data.isnull().sum())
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

#label_encoders = {}  # 각 컬럼의 인코더를 저장할 딕셔너리
for col in label_cols:
    le = LabelEncoder()
    adult_data[col] = le.fit_transform(adult_data[col])
print("완")

# One-Hot Encoding
categorical_cols = ["workclass", "marital-status", "occupation", "relationship", "race"]
adult_data = pd.get_dummies(adult_data, columns=categorical_cols, drop_first=True)

print(adult_data.dtypes)

# bool to int
adult_data = adult_data.astype(int)
 
print("\nData type after handling:")
print(adult_data.dtypes)

race_columns = [col for col in adult_data.columns if col.startswith("race_")]
race_labels = pd.Series(
    np.argmax(adult_data[race_columns].values, axis=1),
    index=adult_data.index
).map(dict(enumerate([col.replace("race_", "") for col in race_columns])))
binary_race_labels = race_labels.apply(lambda x: 'White' if x == 'White' else 'Non-White')


###########

# Split features (X) and target (y)
X = adult_data.drop(columns=['income'])
y = adult_data['income']

# 데이터를 80% 훈련용, 20% 테스트용으로 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training Data: {X_train.shape}, Test Data: {X_test.shape}")

print(y.value_counts())

race_train = binary_race_labels.loc[y_train.index]
race_test = binary_race_labels.loc[y_test.index]

# 데이터 스케일링
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Scaler 저장 (훈련한 스케일러를 저장하여 OBI 공격에서도 동일한 변환 적용 가능)
joblib.dump(scaler, "scaler_baseline_regroup.pkl")

# X_test 저장 (OBI 공격에서 사용하기 위해)
np.save("X_test_baseline_regroup.npy", X_test)
print("Scaler and X_test saved for OBI baseline attack.")

# MLP model 생성
def build_target_model():
    model = Sequential([
        Input(shape=(X_train.shape[1],)),  # 입력층
        Dense(64, activation='relu'),  # 은닉층 1
        Dropout(0.3),  # 과적합 방지
        Dense(32, activation='relu'),  # 은닉층 2
        Dense(1, activation='sigmoid')  # 출력층 (이진 분류)
    ])
    
    # 모델 컴파일
    model.compile(optimizer='adam', loss='binary_crossentropy')
    
    return model


# 모델 생성
target_model = build_target_model()
early_stopping = EarlyStopping(monitor='val_loss', patience=5,restore_best_weights=True)

# 모델 학습에 적용
target_model.fit(
    X_train,                  # 훈련 입력
    y_train,       # 훈련 타겟 (Series를 넘파이 배열로)
    epochs=50,                # 에폭 수 (너무 많거나 적지 않게 적당)
    batch_size=32,            # 한 번에 학습할 샘플 수
    validation_data=(X_test, y_test),  # 검증 데이터
    verbose=1,             # 학습 과정 출력 (1: 한 줄씩 출력)
    callbacks=[early_stopping]

)

# === 7. 예측 수행 ===
# 예측 확률과 클래스 레이블 추출
y_pred_prob = target_model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype("int32")

# === 8. 정확도 평가 ===
# 정밀도, 재현율, F1-score 등 출력
print("\n[Adult Baseline Classification Report]:")
print(classification_report(y_test, y_pred))

# === 9. 공정성(Fairness) 평가 ===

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

# 성별과 인종 기준 공정성 메트릭 출력
print("\n\n=== [Baseline 모델 - Fairness] ===")
dpd_race, eod_race = print_fairness_metrics(y_test, y_pred, race_test, "Race")


#==========시각화===========

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
plt.figure(figsize=(6, 6))
plt.plot(recall, precision, marker='.', label='Precision-Recall Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Baseline Target Model Precision-Recall Curve')
plt.legend()
plt.grid()
plt.show()

# Confusion matrix
# Confusion Matrix 계산
cm = confusion_matrix(y_test, (y_pred_prob > 0.5).astype(int))

# 시각화
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Low Income (0)', 'High Income (1)'], yticklabels=['Low Income (0)', 'High Income (1)'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Baseline Target Model Confusion Matrix')
plt.show()

# ============== 공정성 시각화 ==============
'''
# 1. 공정성 메트릭 계산 함수
def get_fairness_metrics(y_true, y_pred, group):
    dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=group)
    eod = equalized_odds_difference(y_true, y_pred, sensitive_features=group)
    return dpd, eod

dpd_race, eod_race = get_fairness_metrics(y_test, y_pred, race_group)
'''

baseline_fairness_df = pd.DataFrame({
    "Sensitive Attribute": [ "Race", "Race"],
    "Fairness Metric": [ "DPD", "EOD"],
    "Baseline": [ dpd_race, eod_race]
})


plt.figure(figsize=(8, 5))
colors = ['#F28E2B', '#FFBE7D']
bars = plt.barh(
    y=[f"{attr} - {metric}" for attr, metric in zip(baseline_fairness_df["Sensitive Attribute"], baseline_fairness_df["Fairness Metric"])],
    width=baseline_fairness_df["Baseline"],
    color=colors
)


# 수치 표시 추가
for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.005, bar.get_y() + bar.get_height()/2, f"{width:.4f}", va='center')


plt.xlabel("Metric Value")
plt.xlim(0, 0.15)
plt.grid(axis="x", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()

# 모델 저장
target_model.save("baseline_regroup_model.h5")
print("Baseline Target Model successfully saved as baseline_regroup_model.h5")
