import pickle
from pathlib import Path
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Настройка страницы
st.set_page_config(
    page_title="Прогноз стоимости автомобилей",
    layout="wide"
)

st.title("Предсказание стоимости автомобилей и анализ данных")
st.markdown(
    "Интерактивное приложение для разведочного анализа данных (EDA), "
    "прогнозирования цены авто с помощью обученной Ridge-регрессии и анализа весов модели."
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.pickle"

@st.cache_resource
def load_artifacts(path=MODEL_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


try:
    artifacts = load_artifacts("model.pickle")
    pipeline = artifacts["pipeline"]
    medians = artifacts["medians"]
    feature_columns = artifacts["feature_columns"]
    num_cols = artifacts["num_cols"]
    cat_cols = artifacts["cat_cols"]
except FileNotFoundError:
    st.error("Файл `model.pickle` не найден! Поместите его в корневую папку репозитория рядом с `app.py`.")
    st.stop()


# Функция предобработки входящих данных (на случай "сырого" CSV с единицами измерения и пропусками)
def preprocess_input(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()

    # Удаляем целевую переменную и name/torque, если они есть в загруженном CSV
    df.drop(columns=["selling_price", "name", "torque"], errors="ignore", inplace=True)

    # Очищаем mileage, engine, max_power от строковых единиц измерения, если они пришли как строки
    for col in ["mileage", "engine", "max_power"]:
        if col in df.columns and df[col].dtype == "object":
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", ".")
                .str.extract(r"(\d+\.?\d*)")[0]
                .astype(float)
            )

    # Заполняем пропуски медианами из тренировочной выборки
    for col, med_val in medians.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med_val)

    # Приводим категориальные колонки к нужному типу
    for col in ["fuel", "seller_type", "transmission", "owner"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str)

    # Оставляем только нужные колонки в строгом порядке
    return df[feature_columns]


# Создаём три вкладки по требованиям задания
tab_eda, tab_predict, tab_weights = st.tabs([
    "1. EDA и графики",
    "2. Прогноз стоимости",
    "3. Веса модели"
])


# ==========================================
# ВКЛАДКА 1: EDA И ГРАФИКИ
# ==========================================
with tab_eda:
    st.header("Разведочный анализ данных (EDA)")
    st.info(
        "Загрузите CSV-файл с данными автомобилей (например, `train.csv` или `test.csv`), "
        "чтобы построить интерактивные графики. Если файл не загружен, ниже отображаются демонстрационные данные."
    )

    eda_file = st.file_uploader("Загрузите CSV для анализа (необязательно)", type=["csv"], key="eda_uploader")

    if eda_file is not None:
        df_eda = pd.read_csv(eda_file)
        # Очистим числовые колонки для корректной отрисовки графиков
        for col in ["mileage", "engine", "max_power"]:
            if col in df_eda.columns and df_eda[col].dtype == "object":
                df_eda[col] = (
                    df_eda[col]
                    .astype(str)
                    .str.replace(",", ".")
                    .str.extract(r"(\d+\.?\d*)")[0]
                    .astype(float)
                )
    else:
        # Генерируем небольшой демонстрационный датасет по медианам модели, чтобы графики работали сразу
        rng = np.random.default_rng(42)
        n_demo = 300
        df_eda = pd.DataFrame({
            "year": rng.integers(2008, 2021, size=n_demo),
            "km_driven": rng.integers(10000, 150000, size=n_demo),
            "mileage": rng.normal(medians.get("mileage", 19.0), 4.0, size=n_demo).clip(8, 32),
            "engine": rng.choice([796, 1197, 1248, 1497, 1995, 2494], size=n_demo),
            "max_power": rng.normal(medians.get("max_power", 82.0), 30.0, size=n_demo).clip(35, 250),
            "seats": rng.choice([5, 7, 8], p=[0.85, 0.12, 0.03], size=n_demo),
            "fuel": rng.choice(["Diesel", "Petrol", "CNG"], p=[0.52, 0.46, 0.02], size=n_demo),
            "seller_type": rng.choice(["Individual", "Dealer", "Trustmark Dealer"], p=[0.82, 0.15, 0.03], size=n_demo),
            "transmission": rng.choice(["Manual", "Automatic"], p=[0.88, 0.12], size=n_demo),
            "owner": rng.choice(["First Owner", "Second Owner", "Third Owner"], p=[0.65, 0.27, 0.08], size=n_demo),
        })
        df_eda["selling_price"] = pipeline.predict(df_eda[feature_columns]).clip(50000, None)

    st.subheader("Предпросмотр данных и базовые статистики")
    st.dataframe(df_eda.head(10), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Гистограмма числового признака")
        available_num = [c for c in ["selling_price", "year", "km_driven", "mileage", "engine", "max_power"] if c in df_eda.columns]
        selected_num = st.selectbox("Выберите числовой признак:", available_num)

        fig_hist, ax_hist = plt.subplots(figsize=(7, 4))
        sns.histplot(df_eda[selected_num].dropna(), bins=35, kde=True, color="steelblue", ax=ax_hist)
        ax_hist.set_title(f"Распределение признака: {selected_num}")
        st.pyplot(fig_hist)

    with col2:
        st.subheader("Матрица корреляций Пирсона")
        corr_df = df_eda.select_dtypes(include="number").corr()
        fig_corr, ax_corr = plt.subplots(figsize=(7, 4))
        sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax_corr)
        ax_corr.set_title("Корреляции числовых признаков")
        st.pyplot(fig_corr)

    if "selling_price" in df_eda.columns:
        st.subheader("Зависимость цены от категориальных признаков (Boxplot)")
        available_cat = [c for c in ["transmission", "fuel", "seller_type", "owner", "seats"] if c in df_eda.columns]
        selected_cat = st.selectbox("Выберите категориальный признак:", available_cat)

        fig_box, ax_box = plt.subplots(figsize=(10, 4))
        sns.boxplot(
            data=df_eda,
            x=selected_cat,
            y="selling_price",
            hue=selected_cat,
            palette="Set2",
            legend=False,
            ax=ax_box
        )
        ax_box.set_yscale("log")
        ax_box.set_title(f"Распределение цены по категориям: {selected_cat} (логарифмическая шкала)")
        st.pyplot(fig_box)


# ==========================================
# ВКЛАДКА 2: ПРОГНОЗ СТОИМОСТИ (РУЧНОЙ И CSV)
# ==========================================
with tab_predict:
    st.header("Прогноз рыночной стоимости автомобиля")

    input_mode = st.radio(
        "Выберите способ ввода данных:",
        ["Ввести параметры автомобиля вручную", "Загрузить CSV-файл с объектами"],
        horizontal=True
    )

    if input_mode == "Ввести параметры автомобиля вручную":
        with st.form("manual_prediction_form"):
            st.subheader("Характеристики автомобиля")
            c1, c2, c3 = st.columns(3)

            with c1:
                year = st.number_input("Год выпуска (year)", min_value=1990, max_value=2026, value=2016, step=1)
                km_driven = st.number_input("Пробег, км (km_driven)", min_value=0, max_value=2000000, value=50000, step=1000)
                mileage = st.number_input("Расход топлива, kmpl (mileage)", min_value=0.0, max_value=50.0, value=float(medians.get("mileage", 19.3)), step=0.1)
                engine = st.number_input("Объём двигателя, CC (engine)", min_value=500.0, max_value=6000.0, value=float(medians.get("engine", 1248.0)), step=50.0)

            with c2:
                max_power = st.number_input("Мощность, bhp (max_power)", min_value=20.0, max_value=600.0, value=float(medians.get("max_power", 81.86)), step=1.0)
                seats = st.selectbox("Количество мест (seats)", options=[2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
                fuel = st.selectbox("Тип топлива (fuel)", options=["Diesel", "Petrol", "CNG", "LPG"])

            with c3:
                transmission = st.selectbox("Коробка передач (transmission)", options=["Manual", "Automatic"])
                seller_type = st.selectbox("Тип продавца (seller_type)", options=["Individual", "Dealer", "Trustmark Dealer"])
                owner = st.selectbox(
                    "Владелец (owner)",
                    options=["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"]
                )

            submitted = st.form_submit_button("Рассчитать стоимость", type="primary")

        if submitted:
            input_df = pd.DataFrame([{
                "year": year,
                "km_driven": km_driven,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "seats": seats,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner
            }])

            processed_df = preprocess_input(input_df)
            prediction = pipeline.predict(processed_df)[0]

            st.success(f"### Прогнозируемая стоимость автомобиля: **{max(0, prediction):,.0f}**")
            if prediction < 0:
                st.warning("Примечание: линейная модель выдала отрицательное значение для слишком старого/бюджетного набора параметров.")

    else:
        st.subheader("Пакетный прогноз по CSV-файлу")
        st.markdown(
            "Загрузите CSV-файл, содержащий столбцы: "
            "`year`, `km_driven`, `mileage`, `engine`, `max_power`, `seats`, `fuel`, `seller_type`, `transmission`, `owner`."
        )
        uploaded_csv = st.file_uploader("Выберите CSV-файл", type=["csv"], key="predict_uploader")

        if uploaded_csv is not None:
            raw_df = pd.read_csv(uploaded_csv)
            st.write("Загруженные данные (первые 5 строк):")
            st.dataframe(raw_df.head(), use_container_width=True)
            try:
                processed_df = preprocess_input(raw_df)
                preds = pipeline.predict(processed_df)
                result_df = raw_df.copy()
                result_df["predicted_selling_price"] = np.round(preds, 2)
                st.subheader("Результаты прогнозирования")
                st.dataframe(result_df.head(15), use_container_width=True)
                # Кнопка скачивания результата
                csv_output = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                label="Скачать CSV с предсказаниями",
                data=csv_output,
                file_name="predictions.csv",
                mime="text/csv"
                )
            except KeyError as e:
                st.error(f"В загруженном файле отсутствуют обязательные столбцы: {e}")

# ==========================================


# ВКЛАДКА 3: ВИЗУАЛИЗАЦИЯ ВЕСОВ МОДЕЛИ


# ==========================================

with tab_weights:
    st.header("Интерпретация и веса обученной модели (Ridge)")
    st.markdown(
    "На графике ниже показаны коэффициенты линейной модели после стандартизации вещественных признаков "
    "и One-Hot кодирования категориальных. Положительные веса увеличивают прогнозируемую цену, отрицательные — снижают."
    )
    # Извлекаем имена признаков и коэффициенты из Pipeline
    preprocessor_step = pipeline.named_steps["preprocessor"]
    model_step = pipeline.named_steps["model"]
    feature_names = preprocessor_step.get_feature_names_out()
    # Делаем названия признаков более аккуратными (убираем префиксы cat__ и num__)
    clean_names = [name.replace("cat__", "").replace("num__", "") for name in feature_names]
    coefs = model_step.coef_
    weights_df = pd.DataFrame({
        "Признак": clean_names,
        "Вес (коэффициент)": coefs,
        "Модуль веса": np.abs(coefs)
        }).sort_values(by="Вес (коэффициент)", ascending=True)
    # Строим горизонтальный barplot
    fig_w, ax_w = plt.subplots(figsize=(10, max(6, len(weights_df) * 0.35)))
    colors = ["#d9534f" if w < 0 else "#2e8b57" for w in weights_df["Вес (коэффициент)"]]
    ax_w.barh(weights_df["Признак"], weights_df["Вес (коэффициент)"], color=colors)
    ax_w.axvline(0, color="black", linewidth=0.8)
    ax_w.set_title("Веса признаков в обученной Ridge-модели")
    ax_w.set_xlabel("Значение коэффициента")
    plt.tight_layout()
    st.pyplot(fig_w)
    with st.expander("Посмотреть таблицу с точными значениями весов"):
        st.dataframe(
        weights_df.sort_values(by="Модуль веса", ascending=False)[["Признак", "Вес (коэффициент)"]],
        use_container_width=True
        )
