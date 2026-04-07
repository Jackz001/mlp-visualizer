from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. 启动时仅加载保存的模型（不需要 Scaler）
model = joblib.load('water_hgb_model.pkl')

# 2. 定义前端传过来的数据格式
class WaterInput(BaseModel):
    month: float
    temp: float
    pop: float
    rain: float

# 3. 编写预测接口
@app.post("/predict")
def predict_water(data: WaterInput):
    # 第一步：根据前端传来的月份，实时计算“夏季指数”
    # 公式必须与训练时完全一致
    summer_index = np.cos((data.month - 1) * 2 * np.pi / 12)
    
    # 将人口单位转换为百万（如果前端传的是 5.5 代表 550万，视您的业务逻辑而定）
    # 如果前端传的已经是真实人数（比如 5500000），则不需要这行
    actual_pop = data.pop 

    # 第二步：构造 DataFrame（特征名称和顺序必须与训练时的 features 列表严格一致！）
    # 顺序为: ['Summer_Index', 'Temp_max', 'Population', 'Rainfall']
    input_df = pd.DataFrame([{
        'Summer_Index': summer_index,
        'Temp_max': data.temp,
        'Population': actual_pop,
        'Rainfall': data.rain
    }])

    # 第三步：进行预测
    prediction = model.predict(input_df)[0]

    # 返回结果给前端
    return {
        "status": "success",
        "predicted_consumption_ML": float(prediction)
    }