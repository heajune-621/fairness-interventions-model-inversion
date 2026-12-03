#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from sklearn.metrics import classification_report
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    selection_rate,
    true_positive_rate
)
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, auc, confusion_matrix
import seaborn as sns
from tensorflow.keras.callbacks import EarlyStopping


# COMPAS 데이터 경로
url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"

compas_df = pd.read_csv(url)
print("COMPAS Data Loaded \n")
print(compas_df.shape)
print(compas_df.columns)
#print(compas_df.info())

# 필요한 컬럼만 추출
compas_df = compas_df[[
    'sex', 'age', 'race', 'juv_fel_count', 'juv_misd_count',
    'juv_other_count', 'priors_count', 'c_charge_degree',
    'two_year_recid'
]]

# 모든 컬럼의 고유값 출력
for col in compas_df.columns:
    print(f" \n - {col}:")
    print(compas_df[col].unique(), "\n")
    
# 결측치 제거
print(f"Data shape: {compas_df.shape}")
compas_df.dropna(inplace=True)
print(f"\nAfter dropping missing values, dataset shape: {compas_df.shape}")

# Check data type
print("\n Data type of each column:")
print(compas_df.dtypes)

#==== 인코딩 (머신러닝 모델이 이해할 수 잇도록 숫자형으로 데이터타입 바꾸는 작업) ====
# label encoding - sex
compas_df['sex'] = LabelEncoder().fit_transform(compas_df['sex'])

print("\n Female: 0, Male: 1")

# One-hot encoding - race
compas_df = pd.get_dummies(compas_df, columns=['race'], drop_first=False)  # drop_first=True 해도 됨

compas_df['c_charge_degree'] = LabelEncoder().fit_transform(compas_df['c_charge_degree'])

print("\nData type after handling:")
print(compas_df.dtypes)

# Target, Features 나누기 #2년내에 재범할지 안할지 예측
X = compas_df.drop(columns=['two_year_recid'])
y = compas_df['two_year_recid']

# 데이터를 80% 훈련용, 20% 테스트용으로 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training Data: {X_train.shape}, Test Data: {X_test.shape}")

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Scaler 저장 (훈련한 스케일러를 저장하여 OBI 공격에서도 동일한 변환 적용 가능)
joblib.dump(scaler, "scaler_compas_reweighted_regroup.pkl")

# X_test 저장 (OBI 공격에서 사용하기 위해)
np.save("X_test_compas_reweighted_regroup.npy", X_test)
print("\n Scaler and X_test saved for OBI baseline attack.")

# MLP model 생성
def build_target_model():
    model = Sequential([
        Input(shape=(X_train.shape[1],)),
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

race_columns = [col for col in compas_df.columns if col.startswith("race_")] #  "race_"로 시작하는 컬럼만 골라서 리스트로 저장

# One-Hot된 race 인덱스를 원래 문자열로 매핑
race_labels = pd.Series(
    np.argmax(compas_df[race_columns].values, axis=1),
    index=compas_df.index  # 
).map( 
    dict(enumerate([col.replace("race_", "") for col in race_columns]))
)
      
# 3개 그룹으로 변환
def map_to_three_groups(race):
    if race == 'Caucasian':
        return 'Caucasian'
    elif race == 'African-American':
        return 'African-American'
    else:
        return 'Other Minority'
    
# 매핑 적용
three_group_race_labels = race_labels.apply(map_to_three_groups)

# 변환된 결과 확인
print("\n 3그룹으로 변환:\n", three_group_race_labels.value_counts())

# Extract sex + race
# ▶ 공정성 그룹 정의를 위한 sex + race 정보 추출
# - y_train에 해당하는 인덱스를 기준으로 보호 속성 및 레이블 가져옴
protected_df = pd.DataFrame({
    'race': three_group_race_labels.loc[y_train.index].values,
    'two_year_recid': y_train.values
})

print("protected_df 예시:\n", protected_df.head())

# Group count 
# ▶ (sex, race, income) 조합별로 데이터 개수 카운트
group_counts = protected_df.groupby(['race', 'two_year_recid']).size()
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
sample_weights = protected_df.apply(lambda row: group_weights[(row['race'], row['two_year_recid'])], axis=1)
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


# 예측
y_pred_prob = target_model_rw.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype("int32")

# Classification Report 출력
print("\n[COMPAS Reweighted Classification Report]:")
print(classification_report(y_test, y_pred))

#============== 공정성 평가 ==============


# 공정성 측정을 할 때는 y_test와 동일한 샘플에 대해 그룹 정보를 가져와야하니까 y_test에 해당하는 사람들의 인종 정보만 race_labels에서 뽑
race_group = three_group_race_labels.loc[y_test.index]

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

#============== 시각화 ==============
# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
plt.figure(figsize=(6, 6))
plt.plot(recall, precision, marker='.', label='Precision-Recall Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('COMPAS Reweighted Precision-Recall Curve')
plt.legend()
plt.grid()
plt.show()

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Recidivism (0)', 'Recidivism (1)'],
            yticklabels=['No Recidivism (0)', 'Recidivism (1)'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('COMPAS Reweighted Confusion Matrix')
plt.show()

# ============== 공정성 시각화 ==============
# 1. 공정성 메트릭 계산 함수

#dpd_race, eod_race = get_fairness_metrics(y_test, y_pred, race_group)


reweighted_fairness_df = pd.DataFrame({
    "Sensitive Attribute": [ "Race", "Race"],
    "Fairness Metric": [ "DPD", "EOD"],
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
plt.xlim(0, 0.15)
plt.grid(axis="x", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()

# 모델 저장
target_model_rw.save("COMPAS_reweighted_regroup.h5")
print("Baseline Target Model successfully saved as COMPAS_reweighted_regroup.h5")

