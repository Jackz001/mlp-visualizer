import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression

np.random.seed(42)
n = 2000

# 1. 生成符合悉尼业务逻辑的合成训练数据
months = np.random.randint(1, 13, n)

# 悉尼各月典型气温 (°C)
temp_by_month = {1:28,2:27,3:25,4:22,5:19,6:16,7:15,8:17,9:20,10:23,11:25,12:27}
temps = np.array([np.random.normal(temp_by_month[m], 2) for m in months])

# 悉尼各月典型降雨 (mm)
rain_by_month = {1:100,2:115,3:130,4:120,5:110,6:120,7:100,8:90,9:80,10:80,11:80,12:90}
rainfall = np.clip(np.array([np.random.normal(rain_by_month[m], 20) for m in months]), 0, None)

population = np.random.uniform(4.5e6, 6.0e6, n)
summer_index = np.cos((months - 1) * 2 * np.pi / 12)

# 业务规律：夏季(+), 高温(+), 人口(+), 降雨(-)
water = (
    200000
    + summer_index * 60000          # 夏季效应：12/1/2月用水最高
    + (temps - 15) * 8000           # 温度：每升高1°C +8000 ML
    + (population - 4.5e6) * 0.08  # 人口：每增加100万 +80000 ML
    - (rainfall - 80) * 500         # 降雨：每增加1mm -500 ML
    + np.random.normal(0, 15000, n)
)
water = np.clip(water, 80000, None)

# 2. 构建 DataFrame 并生成 Summer_Index 特征（与 app.py 一致）
df = pd.DataFrame({
    'Month': months, 'Temp_max': temps,
    'Rainfall': rainfall, 'Population': population,
    'Water_Consumption_ML': water
})
df['Summer_Index'] = np.cos((df['Month'] - 1) * 2 * np.pi / 12)

# 3. 提取特征和目标变量
# 特征顺序必须与 app.py 中 input_df 的列顺序严格一致
features = ['Summer_Index', 'Temp_max', 'Population', 'Rainfall']
X = df[features]
y = df['Water_Consumption_ML']

# 4. 训练线性回归模型
model = LinearRegression()
model.fit(X, y)

# 5. 保存模型
joblib.dump(model, 'water_hgb_model.pkl')
print("模型已成功保存为: water_hgb_model.pkl")