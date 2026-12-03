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
#print(adult_data.info())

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

label_encoders = {}  # 각 컬럼의 인코더를 저장할 딕셔너리
for col in label_cols:
    le = LabelEncoder()
    adult_data[col] = le.fit_transform(adult_data[col])

# One-Hot Encoding
categorical_cols = ["workclass", "marital-status", "occupation", "relationship", "race"]
adult_data = pd.get_dummies(adult_data, columns=categorical_cols, drop_first=True)

print(adult_data.dtypes)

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
joblib.dump(scaler, "scaler_reweighted_regroup.pkl")

# X_test 저장 (OBI 공격에서 사용하기 위해)
np.save("X_test_reweighted_regroup.npy", X_test)
print("Scaler and X_test saved for OBI reweighted attack.")

# MLP model 생성
def build_target_model():
    model = Sequential([
        Input(shape=(X_train.shape[1],)),  # 입력층 (이전에는 Dense(64, activation='relu', input_shape=(X_train.shape[1],)) )
        Dense(64, activation='relu'),  # 은닉층 1
        Dropout(0.3),  # 과적합 방지
        Dense(32, activation='relu'),  # 은닉층 2
        Dense(1, activation='sigmoid')  # 출력층 (이진 분류)
    ])
    
    # 모델 컴파일
    model.compile(optimizer='adam', loss='binary_crossentropy')
    
    return model

########## Reweighting ##########
#################################

print("\n=== [1] Reweighting: 시작 ===")

# Store original race labels 
## 하는 이유: - One-Hot으로 분해된 race 값을 다시 문자열(label)로 복원해서 (sex, race, income) 조합 기반의 group-wise weighting 계산 가능하게 함
race_columns = [col for col in adult_data.columns if col.startswith("race_")] #  "race_"로 시작하는 컬럼만 골라서 리스트로 저장

# One-Hot된 race 인덱스를 원래 문자열로 매핑
race_labels = pd.Series(
    np.argmax(adult_data[race_columns].values, axis=1),
    index=adult_data.index  # 
).map( 
    dict(enumerate([col.replace("race_", "") for col in race_columns]))
)

print("\n원래 문자열로 복구 완료 \n",race_labels.value_counts())

# White vs Non-White로 변환
binary_race_labels = race_labels.apply(lambda x: 'White' if x == 'White' else 'Non-White')

# 확인
print("\nWhite vs Non-White로 변환\n", binary_race_labels.value_counts())


# y_train(훈련 데이터 인덱스)에 해당하는 race와 income 값을 묶어서 새로운 DataFrame을 만듦
# race + income 조합별로 group weight를 계산하기 위함이다.
protected_df = pd.DataFrame({
    'race': binary_race_labels.loc[y_train.index].values,
    'income': y_train.values,
})

print("protected_df 예시:\n", protected_df.head())

# Group count 
group_counts = protected_df.groupby(['race', 'income']).size()
print("\n[Group Counts]:\n", group_counts)

# Compute weights
# ▶ 각 그룹의 샘플 가중치(weight) 계산
# - 적은 샘플을 가진 그룹일수록 높은 weight 부여
# - 전체 샘플 수와 그룹 개수 기반으로 정규화
total = len(protected_df)
group_weights = (1 / group_counts) * total / len(group_counts)
group_weights = group_weights.to_dict()

for k, v in group_weights.items():
    print(f"  {k}: {v:.4f}")

# Assign weights to samples
# ▶ 각 샘플에 해당하는 가중치 할당
# - protected_df의 각 row에 대해 group_weights에서 weight lookup
sample_weights = protected_df.apply(lambda row: group_weights[( row['race'], row['income'])], axis=1)

print("\nSample Weights 예시:\n", sample_weights.head())
protected_df['sample_weight'] = sample_weights

# Train reweighted model
print("\n=== [2] 모델 학습 시작 ===")
target_model_rw = build_target_model()

early_stopping = EarlyStopping(monitor='val_loss', patience=5,restore_best_weights=True)

# ▶ 샘플별 가중치 기반으로 모델 학습 수행
# - sample_weight: 각 샘플의 중요도를 모델 학습에 반영
target_model_rw.fit(
    X_train,                  # 훈련 입력
    y_train,       # 훈련 타겟 (Series를 넘파이 배열로)
    epochs=50,                # 에폭 수 (너무 많거나 적지 않게 적당)
    batch_size=32,            # 한 번에 학습할 샘플 수
    validation_data=(X_test, y_test),  # 검증 데이터
    verbose=1,                # 학습 과정 출력 (1: 한 줄씩 출력)
    sample_weight=sample_weights.to_numpy(), # 💡 이 부분이 꼭 들어가야 함
    callbacks=[early_stopping]
    
)

# === 7. 예측 수행 ===
# 예측 확률과 클래스 레이블 추출
y_pred_prob = target_model_rw.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype("int32")

# === 8. 정확도 평가 ===
# 정밀도, 재현율, F1-score 등 출력
print("\n[Adult reweighted Classification Report]:")
print(classification_report(y_test, y_pred))

# === 9. 공정성(Fairness) 평가 ===
# 성별 및 인종 기준 그룹 정보 준비
race_group = binary_race_labels.loc[y_test.index]
sex_group = adult_data.loc[y_test.index, 'sex']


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

# 성별과 인종 기준 공정성 메트릭 출력
print("\n\n=== [reweighted 모델 - Fairness] ===")
print_fairness_metrics(y_test, y_pred, race_group, "Race")



#==========시각화===========

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
plt.figure(figsize=(6, 6))
plt.plot(recall, precision, marker='.', label='Precision-Recall Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('reweighted Target Model Precision-Recall Curve')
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
plt.title('reweighted Target Model Confusion Matrix')
plt.show()

# ============== 공정성 시각화 ==============
# 1. 공정성 메트릭 계산 함수
def get_fairness_metrics(y_true, y_pred, group):
    dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=group)
    eod = equalized_odds_difference(y_true, y_pred, sensitive_features=group)
    return dpd, eod

dpd_race, eod_race = get_fairness_metrics(y_test, y_pred, race_group)

reweighted_fairness_df = pd.DataFrame({
    "Sensitive Attribute": ["Race", "Race"],
    "Fairness Metric": ["DPD", "EOD"],
    "Reweighted": [dpd_race, eod_race]
})


plt.figure(figsize=(8, 5))
colors = [ '#F28E2B', '#FFBE7D']
bars = plt.barh(
    y=[f"{attr} - {metric}" for attr, metric in zip(reweighted_fairness_df["Sensitive Attribute"], reweighted_fairness_df["Fairness Metric"])],
    width=reweighted_fairness_df["Reweighted"],
    color=colors
)

# 수치 표시 추가
for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.005, bar.get_y() + bar.get_height()/2, f"{width:.4f}", va='center')

plt.xlabel("Metric Value")
plt.xlim(0, 0.1)
plt.grid(axis="x", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()

# Save model
target_model_rw.save("target_model_reweighted_regroup.h5")
print("\nModel saved as target_model_reweighted_regroup.h5")
