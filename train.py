# train.py
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
import os

# 텐서플로우 경고 메시지 숨기기 (깔끔한 화면을 위해)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("📊 [1/4] 가상의 거시경제 및 주가 데이터를 생성 중입니다...")
# 1. 가상의 과거 데이터 생성 (금리, 유가 -> 주가 순)
np.random.seed(42)
data_length = 200

synthetic_oil = np.random.uniform(70, 110, data_length)
synthetic_interest = np.random.uniform(2.5, 5.5, data_length)
# 유가와 금리가 낮을 때 주가가 오르는 가상의 법칙 부여
synthetic_stock = 50000 + (100 - synthetic_oil) * 200 - (synthetic_interest * 1000) + np.random.normal(0, 1000, data_length)

df = pd.DataFrame({
    'oil': synthetic_oil,
    'interest': synthetic_interest,
    'stock': synthetic_stock
})

print("⚙️ [2/4] AI가 이해하기 쉽도록 데이터를 0~1 사이로 압축(스케일링)합니다...")
# 2. 데이터 정규화
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df)

# 3. 시계열 데이터 가공 (과거 5일 치를 보고 다음날 주가를 예측하도록 설정)
X, y = [], []
lookback = 5

for i in range(lookback, len(scaled_data)):
    X.append(scaled_data[i-lookback:i]) # 과거 5일의 [유가, 금리, 주가]
    y.append(scaled_data[i, 2])         # 오늘의 [주가] 정답

X, y = np.array(X), np.array(y)

print("🧠 [3/4] LSTM 인공신경망 두뇌를 조립하고 학습을 시작합니다! (약 10초 소요)")
# 4. LSTM 인공신경망 구조 설계 및 학습
model = Sequential([
    LSTM(32, input_shape=(X.shape[1], X.shape[2]), return_sequences=False),
    Dense(16, activation='relu'),
    Dense(1) # 최종 예측 주가 1개 출력
])

model.compile(optimizer='adam', loss='mean_squared_error')

# 인공지능 학습 시작 (20회 반복 공부)
model.fit(X, y, epochs=20, batch_size=8, verbose=1)

print("💾 [4/4] 학습 완료! 똑똑해진 AI 뇌를 파일로 저장합니다...")
# 5. 학습 완료된 모델(뇌)을 파일로 저장
model.save('lstm_stock_model.keras')
print("✅ 대성공! 'lstm_stock_model.h5' 파일이 폴더에 생성되었습니다.")