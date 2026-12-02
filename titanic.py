"""以隨機森林預測 Titanic 乘客生存機率的 Streamlit 應用程式。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


DATA_PATH = Path(__file__).with_name("titanic_clean.csv")
FEATURES = [
    "pclass", "sex", "age", "sibsp", "parch", "fare", "alone",
    "embarked_C", "embarked_Q", "embarked_S",
]
TARGET = "survived"

st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢", layout="centered")


@st.cache_data
def load_data() -> pd.DataFrame:
    """讀取第一階段輸出的清理資料。"""
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model(data: pd.DataFrame) -> RandomForestClassifier:
    """使用固定亂數種子訓練隨機森林，方便重現結果。"""
    x_train, _, y_train, _ = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=42, stratify=data[TARGET]
    )
    model = RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=2, random_state=42, class_weight="balanced"
    )
    model.fit(x_train, y_train)
    return model


st.title("🚢 Titanic 乘客生存預測")
st.write("輸入乘客資料後，模型會估計這位乘客的生存機率。這是教學示範，預測結果不代表歷史事實。")

if not DATA_PATH.exists():
    st.error(f"找不到資料檔：{DATA_PATH.name}")
    st.code("python prepare_data.py\nstreamlit run titanic.py", language="bash")
    st.stop()

try:
    dataset = load_data()
except (OSError, pd.errors.ParserError) as error:
    st.error(f"無法讀取 {DATA_PATH.name}：{error}")
    st.stop()

missing_columns = set(FEATURES + [TARGET]) - set(dataset.columns)
if missing_columns:
    st.error("CSV 缺少必要欄位：" + ", ".join(sorted(missing_columns)))
    st.stop()

model = train_model(dataset)
st.caption(f"模型使用 {len(dataset):,} 筆清理後資料訓練。")

with st.form("passenger_form"):
    st.subheader("乘客資料")
    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox("船艙等級", [1, 2, 3], format_func=lambda value: f"{value} 等艙")
        sex_label = st.selectbox("性別", ["女性", "男性"])
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        fare = st.number_input("票價", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
    with col2:
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
        embarked_label = st.selectbox("登船港口", ["南安普敦 (S)", "瑟堡 (C)", "皇后鎮 (Q)"])
        alone = st.checkbox("獨自旅行", value=True)
    submitted = st.form_submit_button("預測生存機率", type="primary", use_container_width=True)

if submitted:
    # 將表單選項轉成與訓練 CSV 相同的欄位格式。
    embarked_code = {"南安普敦 (S)": "S", "瑟堡 (C)": "C", "皇后鎮 (Q)": "Q"}[embarked_label]
    passenger = pd.DataFrame([{
        "pclass": pclass,
        "sex": 0 if sex_label == "女性" else 1,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "alone": int(alone),
        "embarked_C": int(embarked_code == "C"),
        "embarked_Q": int(embarked_code == "Q"),
        "embarked_S": int(embarked_code == "S"),
    }], columns=FEATURES)
    probability = float(model.predict_proba(passenger)[0][1])
    prediction = int(probability >= 0.5)
    st.subheader("預測結果")
    st.metric("預估生存機率", f"{probability:.1%}")
    if prediction:
        st.success("模型預測：較可能生存")
    else:
        st.info("模型預測：較可能未能生存")
