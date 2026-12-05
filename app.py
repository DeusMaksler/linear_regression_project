import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(
    page_title="Прогноз стоимости автомобиля",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        st.error(f"Файл модели {path} не найден. Убедитесь, что он лежит в папке с приложением.")
        st.stop()
    return joblib.load(path)

@st.cache_data
def load_eda_data(path):
    if not os.path.exists(path):
        st.error(f"Файл данных {path} не найден.")
        st.stop()
    return pd.read_csv(path)

MODEL_PATH = "ridge_model.pkl"
EDA_DATA_PATH = "eda_data.csv"
EXAMPLE_CSV_PATH = "example_cars.csv"

settings = load_model(MODEL_PATH)
eda_df = load_eda_data(EDA_DATA_PATH)

model = settings["model"]
encoder = settings["encoder"]
scaler = settings["scaler"]

# Пайплайн предобрабоки датасетов
def preprocess_data(df):
    df = df.copy()
    
    df = df.drop(columns=settings["drop_cols"], errors="ignore")
    
    for col in settings["cols_to_clean"]:
        if col in df.columns and df[col].dtype == object:
            df[col] = df[col].str.replace(settings["regex_pattern"], "", regex=True)
            df[col] = pd.to_numeric(df[col], errors="coerce")
            
    df = df.fillna(settings["fill_medians"])
    
    for col in settings["cols_to_int"]:
        if col in df.columns:
            df[col] = df[col].astype(int)
            
    encoded_cols = encoder.transform(df[settings["recode_cols"]])
    df = pd.concat([df.drop(columns=settings["recode_cols"]), encoded_cols], axis=1)
    
    df = df.reindex(columns=settings["feature_names"], fill_value=0)
    
    df[settings["scale_cols"]] = scaler.transform(df[settings["scale_cols"]])
    
    return df

tab_prediction, tab_eda, tab_weights = st.tabs([
    "Прогноз стоимости",
    "Анализ данных",
    "Коэффициенты модели"
])

# Вкладка прогноза
with tab_prediction:
    st.title("Прогноз стоимости автомобиля")
    
    tab_manual, tab_csv = st.tabs(["Ручной ввод", "Загрузить CSV"])
    
    # Таб с ручным вводом
    with tab_manual:
        st.subheader("Ввод параметров автомобиля")
        
        # Значения по умолчанию
        defaults = {
            'year': 2020, 'km_driven': 5000, 'fuel': 'Petrol', 
            'seller_type': 'Individual', 'transmission': 'Manual', 
            'owner': 'Second Owner', 'mileage': 19.0, 
            'engine': 1194, 'max_power': 94.68, 'seats': 5
        }
        
        col1, col2 = st.columns(2)
        
        with col1:
            year = st.number_input("Год выпуска (year)", value=defaults['year'])
            km_driven = st.number_input("Пробег (km_driven)", value=defaults['km_driven'])
            mileage = st.number_input("Расход топлива (mileage)", value=defaults['mileage'])
            engine = st.number_input("Объем двигателя (engine)", value=defaults['engine'])
            max_power = st.number_input("Мощность (max_power)", value=defaults['max_power'])
            seats = st.number_input("Количество мест (seats)", value=defaults['seats'])
            
        with col2:
            fuel = st.selectbox("Тип топлива (fuel)", ['Diesel', 'Petrol', 'LPG', 'CNG'], index=1)
            seller_type = st.selectbox("Тип продавца (seller_type)", ['Individual', 'Dealer', 'Trustmark Dealer'], index=0)
            transmission = st.selectbox("Коробка передач (transmission)", ['Manual', 'Automatic'], index=0)
            owner = st.selectbox("Владелец (owner)", ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'], index=1)
            
        if st.button("Рассчитать стоимость"):
            input_data = {
                'year': year, 'km_driven': km_driven, 'fuel': fuel, 
                'seller_type': seller_type, 'transmission': transmission, 
                'owner': owner, 'mileage': mileage, 
                'engine': engine, 'max_power': max_power, 'seats': seats
            }
            
            df_single = pd.DataFrame([input_data])
            df_processed = preprocess_data(df_single)
            pred = model.predict(df_processed)[0]
            
            st.success(f"Прогнозируемая стоимость автомобиля: {pred:,.2f}")

    # Таб с вводом через csv 
    with tab_csv:
        st.subheader("Загрузка файла")
        
        if os.path.exists(EXAMPLE_CSV_PATH):
            with open(EXAMPLE_CSV_PATH, "rb") as f:
                st.download_button(
                    label="Скачать пример данных (example_cars.csv)",
                    data=f,
                    file_name="example_cars.csv",
                    mime="text/csv"
                )
        
        uploaded_file = st.file_uploader("Загрузите ваш CSV файл", type=["csv"])
        
        if uploaded_file is not None:
            df_input = pd.read_csv(uploaded_file)
            df_processed = preprocess_data(df_input)
            predictions = model.predict(df_processed)
            
            result_df = df_input.copy()
            result_df["predicted_price"] = predictions
            
            st.subheader("Результаты (первые 15 строк)")
            st.dataframe(result_df.head(15))
            
            csv_out = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Скачать результаты с прогнозом",
                data=csv_out,
                file_name="predictions_result.csv",
                mime="text/csv"
            )

# Вкладка с графиками
with tab_eda:
    st.title("Разведочный анализ данных")
    
    eda_tab1, eda_tab2 = st.tabs(["Распределения по категориям", "Корреляционная матрица"])
    
    with eda_tab1:
        categorical_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'seats']
        
        fig, axes = plt.subplots(3, 2, figsize=(14, 16))
        axes = axes.flatten()
        
        for i, col in enumerate(categorical_cols):
            sns.boxplot(
                data=eda_df, x=col, y="selling_price", 
                ax=axes[i], palette="Set2", showfliers=False
            )
            axes[i].set_title(f"Распределение цены по признаку: {col}", fontsize=12)
            axes[i].set_xlabel(col)
            axes[i].set_ylabel("Цена")
            axes[i].tick_params(axis='x', rotation=45)
            
        axes[5].axis('off')
        plt.tight_layout()
        st.pyplot(fig)
        
    with eda_tab2:
        st.subheader("Корреляционная матрица числовых признаков")
        st.markdown("Признак 'seats' исключен, так как рассматривается как категориальный.")
        
        numeric_cols_for_corr = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'selling_price']
        corr_matrix = eda_df[numeric_cols_for_corr].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            corr_matrix, annot=True, cmap="coolwarm", center=0, 
            fmt=".2f", vmin=-1, vmax=1, ax=ax
        )
        plt.tight_layout()
        st.pyplot(fig)

# Вкладка с весами модели
with tab_weights:
    st.title("Коэффициенты модели Ridge, полученной грид-сёрчем")
    
    weights = pd.Series(model.coef_, index=settings["feature_names"])
    weights_sorted = weights.reindex(weights.abs().sort_values(ascending=False).index)
    
    st.write(f"Свободный член: **{model.intercept_:,.2f}**")
    
    fig, ax = plt.subplots(figsize=(12, max(6, len(weights_sorted) * 0.4)))
    sns.barplot(x=weights_sorted.values, y=weights_sorted.index, ax=ax, palette="coolwarm")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title("Веса признаков модели")
    ax.set_xlabel("Значение веса")
    ax.set_ylabel("Признак")
    plt.tight_layout()
    st.pyplot(fig)
    
    st.subheader("Таблица весов")
    st.dataframe(weights_sorted.rename("weight").to_frame().style.format({"weight": "{:.4f}"}))