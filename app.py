import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

st.set_page_config(page_title="EDA + Ridge Regression", layout="wide")

@st.cache_resource
def load_artifacts_safe():
    try:
        artifacts = joblib.load("model.pkl")
        return artifacts, None
    except Exception as e:
        return None, e


def main():
    artifacts, error = load_artifacts_safe()

    st.title("EDA + Ridge Regression + визуализация весов")

    if error is not None:
        st.error(f"Ошибка при загрузке model.pkl: {error}")
        st.stop()

    model = artifacts["model"]
    feature_names = artifacts["feature_names"]
    transformed_feature_names = artifacts.get("transformed_feature_names", None)
    target_name = artifacts.get("target_name", None)


    st.header("1. Загрузка данных для EDA")
    uploaded_file = st.file_uploader("Загрузите CSV-файл", type=["csv"], key="eda")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.subheader("Первые строки данных")
        st.dataframe(df.head())

        st.subheader("Информация о датасете")
        st.write(f"Размер: {df.shape[0]} строк, {df.shape[1]} столбцов")
        st.write("Типы колонок:")
        st.write(df.dtypes)

        st.write("Статистическое описание числовых колонок:")
        st.write(df.describe())

        st.write("Статистическое описание категориальных колонок:")
        st.write(df.describe(include=['object', 'category']))

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        categoric_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        # --- Корреляция + pairplot ---
        if numeric_cols:
            st.subheader("Корреляционная матрица числовых признаков")
            corr = df[numeric_cols].corr()

            fig, ax = plt.subplots()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', ax=ax)
            st.pyplot(fig)

            st.subheader("Парные графики числовых признаков")
            g = sns.pairplot(df[numeric_cols])
            st.pyplot(g.fig)

        # --- Категориальные ---
        if categoric_cols:
            st.subheader("Распределение категориальных признаков")
            for col in categoric_cols:
                st.write(f"Распределение для {col}:")
                fig, ax = plt.subplots(figsize=(8, 3))
                sns.countplot(data=df, x=col, ax=ax)
                ax.tick_params(axis="x", rotation=45)
                st.pyplot(fig)

    else:
        st.info("Пока файл не загружен.")

    # ===================== 2. ПРЕДСКАЗАНИЯ =====================

    st.header("2. Прогнозирование с помощью Ridge Regression")

    mode = st.radio("Выберите режим ввода данных:", ("CSV-файл", "Ручной ввод"))

    if mode == "CSV-файл":
        file_reg = st.file_uploader("Загрузите CSV-файл для прогнозирования", type=["csv"], key="regression")

        if file_reg is not None:
            df_reg = pd.read_csv(file_reg)
            st.subheader("Первые строки данных для прогнозирования")
            st.dataframe(df_reg.head())

            missing = [f for f in feature_names if f not in df_reg.columns]
            if missing:
                st.error(f"В загруженном файле отсутствуют необходимые признаки: {missing}")
            else:
                X = df_reg[feature_names]
                predictions = model.predict(X)
                df_reg["Predictions"] = predictions

                st.subheader("Результаты прогнозирования")
                st.dataframe(df_reg.head(50))

                csv = df_reg.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Скачать результаты прогнозирования в CSV",
                    data=csv,
                    file_name="predictions.csv",
                    mime="text/csv",
                )

    elif mode == "Ручной ввод":
        st.subheader("Введите значения признаков")
        input_values = {}
        for feat in feature_names:
            val = st.text_input(feat, "")
            input_values[feat] = val

        if st.button("Сделать предсказание"):
            row = []
            for feat in feature_names:
                v = input_values[feat]
                try:
                    row.append(float(v))
                except ValueError:
                    row.append(v)

            X_obj = pd.DataFrame([row], columns=feature_names)
            pred = model.predict(X_obj)[0]
            st.success(f"Предсказание модели: {pred}")


    st.header("3. Визуализация весов/коэффициентов модели")
    if hasattr(model, "named_steps"):
        last_step = model.named_steps.get("model", None)
    else:
        last_step = model

    coef = None
    if last_step is not None and hasattr(last_step, "coef_"):
        coef = last_step.coef_

    if coef is not None:
        coef = np.array(coef)

        if transformed_feature_names is not None and len(coef) == len(transformed_feature_names):
            labels = transformed_feature_names
        else:
            labels = [f"feature_{i}" for i in range(len(coef))]

        weights_df = pd.DataFrame({
            "feature": labels,
            "weight": coef
        })
        weights_df["abs_weight"] = weights_df["weight"].abs()
        weights_df = weights_df.sort_values("abs_weight", ascending=True).tail(10)

        st.subheader("Крупнейшие по модулю коэффициенты модели Ridge")
        st.dataframe(weights_df[["feature", "weight"]])

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(weights_df["feature"], weights_df["weight"])
        ax.set_xlabel("Коэффициент")
        ax.set_title("Крупнейшие по модулю коэффициенты Ridge")
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.info("Не удалось извлечь коэффициенты.")


if __name__ == "__main__":
    main()