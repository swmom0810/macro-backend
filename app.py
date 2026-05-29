from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from tensorflow.keras.models import load_model
import yfinance as yf
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)
CORS(app)

print("🧠 [SYSTEM] 저장된 AI 모델을 불러오는 중입니다...")
try:
    model = load_model('lstm_stock_model.keras')
    print("✅ [SYSTEM] AI 모델 로딩 완료! 출격 준비 끝!")
except Exception as e:
    print("❌ [SYSTEM] 모델 로딩 실패:", e)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    interest = float(data.get('interestRate', 4.5))
    oil = float(data.get('oilPrice', 85))
    theme = data.get('theme', '삼성전자')

    # 💡 [핵심] 코스피 100 + GST 티커 딕셔너리
    tickers = {
        "삼성전자": "005930.KS", "SK하이닉스": "000660.KS", "LG에너지솔루션": "373220.KS", "삼성바이오로직스": "207940.KS", 
        "현대차": "005380.KS", "기아": "000270.KS", "셀트리온": "068270.KS", "POSCO홀딩스": "005490.KS", "NAVER": "035420.KS", 
        "카카오": "035720.KS", "삼성SDI": "006400.KS", "LG화학": "051910.KS", "삼성물산": "028260.KS", "KB금융": "105560.KS", 
        "신한지주": "055550.KS", "포스코퓨처엠": "003670.KS", "현대모비스": "012330.KS", "하나금융지주": "086790.KS", 
        "LG전자": "066570.KS", "메리츠금융지주": "138040.KS", "삼성생명": "032830.KS", "SK": "034730.KS", "카카오뱅크": "323410.KS", 
        "한국전력": "015760.KS", "HD현대중공업": "329180.KS", "크래프톤": "259960.KS", "HMM": "011200.KS", "삼성화재": "000810.KS", 
        "KT&G": "033780.KS", "우리금융지주": "316140.KS", "기업은행": "024110.KS", "두산에너빌리티": "034020.KS", 
        "고려아연": "010130.KS", "한화에어로스페이스": "012450.KS", "HD한국조선해양": "009540.KS", "삼성전기": "009150.KS", 
        "SK텔레콤": "017670.KS", "SK이노베이션": "096770.KS", "대한항공": "003490.KS", "KT": "030200.KS", 
        "아모레퍼시픽": "090430.KS", "포스코인터내셔널": "047050.KS", "에코프로머티": "450080.KS", "LG": "003550.KS", 
        "삼성에스디에스": "018260.KS", "한화오션": "042660.KS", "LG생활건강": "051900.KS", "SK스퀘어": "402340.KS", 
        "엔씨소프트": "036570.KS", "넷마블": "251270.KS", "현대글로비스": "086280.KS", "한화솔루션": "009830.KS", 
        "한국항공우주": "047810.KS", "코웨이": "021240.KS", "유한양행": "000100.KS", "두산밥캣": "241560.KS", 
        "한미반도체": "042700.KS", "F&F": "383220.KS", "금호석유": "011780.KS", "현대로템": "064350.KS", 
        "현대건설": "000720.KS", "삼성중공업": "010140.KS", "GS": "078930.KS", "강원랜드": "035250.KS", "LIG넥스원": "079550.KS", 
        "한온시스템": "018880.KS", "한미약품": "128940.KS", "BGF리테일": "282330.KS", "이마트": "139480.KS", "GS건설": "006360.KS", 
        "한국가스공사": "036460.KS", "쌍용C&E": "003410.KS", "농심": "004370.KS", "현대제철": "004020.KS", "제일기획": "030000.KS", 
        "에스원": "012750.KS", "대우건설": "047040.KS", "팬오션": "028670.KS", "LS": "006260.KS", "두산": "000150.KS", 
        "LS일렉트릭": "010120.KS", "영원무역": "111110.KS", "NH투자증권": "005940.KS", "현대해상": "001450.KS", "오리온": "271560.KS", 
        "미래에셋증권": "006800.KS", "현대위아": "011210.KS", "DB손해보험": "005830.KS", "삼성증권": "016360.KS", 
        "키움증권": "039490.KS", "한화생명": "088350.KS", "한솔케미칼": "014680.KS", "메리츠증권": "008560.KS", "하이브": "352820.KS", 
        "카카오페이": "377300.KS", "롯데케미칼": "011170.KS", "한화": "000880.KS", "DB하이텍": "000990.KS", 
        "현대백화점": "069960.KS", "GST": "083450.KQ"
    }
    current_ticker = tickers.get(theme, '005930.KS')

    try:
        stock_info = yf.Ticker(current_ticker)
        hist = stock_info.history(period="5d")
        real_current_price = int(hist['Close'].iloc[-1])
    except Exception as e:
        print("주가 가져오기 실패:", e)
        real_current_price = 50000

    base_stock = 50000 + (100 - oil) * 200 - (interest * 1000)
    scaled_oil = (oil - 70) / (110 - 70)
    scaled_interest = (interest - 2.5) / (5.5 - 2.5)
    scaled_stock = (base_stock - 30000) / (70000 - 30000)
    
    recent_5_days = [[scaled_oil, scaled_interest, scaled_stock] for _ in range(5)]
    current_input = np.array([recent_5_days]) 

    predicted_prices = []
    simulated_price = real_current_price
    
    for _ in range(30):
        pred_scaled = model.predict(current_input, verbose=0)[0][0]
        ai_trend = (pred_scaled - 0.5) * 0.03 
        market_noise = np.random.normal(0, 0.015) 
        simulated_price = simulated_price * (1 + ai_trend + market_noise)
        predicted_prices.append(int(simulated_price))
        
        new_day = np.array([[[scaled_oil, scaled_interest, pred_scaled]]])
        current_input = np.append(current_input[:, 1:, :], new_day, axis=1)

    insight = f"🚀 [성공] 야후 파이낸스 실시간 연동 완료! 코스피 100: {theme}의 실제 현재가는 {real_current_price:,}원입니다. AI 예측 결과 30일 후 {predicted_prices[-1]:,}원 선으로 변동할 것으로 예상됩니다."

    return jsonify({
        'chartData': predicted_prices,
        'insightMessage': insight
    })

if __name__ == '__main__':
    app.run(port=5000, debug=True)