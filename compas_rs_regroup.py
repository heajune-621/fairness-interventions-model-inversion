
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
from imblearn.over_sampling import SMOTE
from tensorflow.keras.callbacks import EarlyStopping


# COMPAS 데이터 경로
url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"

compas_df = pd.read_csv(url)
print("COMPAS Data Loaded \n")
print(compas_df.shape)
print(compas_df.columns)
# print(compas_df.info())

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
joblib.dump(scaler, "scaler_compas_resampled_regroup.pkl")

# X_test 저장 (OBI 공격에서 사용하기 위해)
np.save("X_test_compas_resampled_regroup.npy", X_test)
print("\n Scaler and X_test saved for OBI baseline attack.")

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
    X_train_resampled,
    y_train_resampled,
    epochs=50, 
    batch_size=32, 
    validation_data=(X_test, y_test.to_numpy()), 
    verbose=1,
    callbacks=[early_stopping]
    )



# 예측
y_pred_prob = target_model_rs.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype("int32")

# Classification Report 출력
print("\n[COMPAS Resampled Classification Report]:")
print(classification_report(y_test, y_pred))

#============== 공정성 평가 ==============
# 성별 및 인종 정보
sex_group = compas_df.loc[y_test.index, 'sex']

## one-hot 인코딩된 race 데이터를 다시 문자열 형태로
race_columns = [col for col in compas_df.columns if col.startswith("race_")] # 컬럼 중에 race로 시작하는 애들만 모아 리스트로 저  

 # 한 행에서 1이 있는 위치의 인덱스를 찾기 ex.[0, 1, 0, 0] → 1이 있는 인덱스는 1 → 이게 race_Caucasian에 해당
race_labels = pd.Series(
    np.argmax(compas_df[race_columns].values, axis=1),
    index=compas_df.index
).map(dict(enumerate([col.replace("race_", "") for col in race_columns]))) # 위에서 얻은 index를 원래 race 이름을 바꿔줌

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

# 공정성 측정을 할 때는 y_test와 동일한 샘플에 대해 그룹 정보를 가져와야하니까 y_test에 해당하는 사람들의 인종 정보만 race_labels에서 뽑
race_group = three_group_race_labels.loc[y_test.index]

def print_fairness_metrics(y_true, y_pred, group, group_name):
    print(f"\n Fairness Metrics by {group_name}:")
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
plt.title('COMPAS Resampled Precision-Recall Curve')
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
plt.title('COMPAS Resampled Confusion Matrix')
plt.show()

# ============== 공정성 시각화 ==============

resampled_fairness_df = pd.DataFrame({
    "Sensitive Attribute": ["Race", "Race"],
    "Fairness Metric": ["DPD", "EOD"],
    "Resampled": [dpd_race, eod_race]
})

plt.figure(figsize=(8, 5))
colors = ['#F28E2B', '#FFBE7D']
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
plt.xlim(0, 0.7)
plt.grid(axis="x", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()

# 모델 저장
target_model_rs.save("COMPAS_resampled_regroup.h5")
print("Resampled Model successfully saved as COMPAS_resampled_regroup.h5")

