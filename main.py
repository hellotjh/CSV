import streamlit as st
from utils import dataframe_agent
import pandas as pd
st.title("💡 CSV数据分析智能工具")

def build_chart_dataframe(input_data):
    # AI 返回的图表数据通常包含 columns 和 data 两部分。
    # columns 表示列名或横轴标签，data 表示真正要画图的数据。
    columns = input_data.get("columns", [])
    data = input_data.get("data", [])
    # 如果 data 为空，直接返回空 DataFrame，后面 create_chart 会给用户提示。
    if not data:
        return pd.DataFrame()
    # 情况 1：data 本身就是字典，例如 {"A": [1, 2], "B": [3, 4]}。
    # pandas 可以直接把字典转成 DataFrame。
    if isinstance(data, dict):
        df_data = pd.DataFrame(data)
    # 情况 2：data 是一维列表，例如 [34, 21]。
    # 这是之前报错的主要原因：一维数据不能直接配多个 columns 创建二维表格。
    elif isinstance(data, list) and not isinstance(data[0], (list, tuple, dict)):
        # 如果 columns 的数量刚好和 data 数量一致，就把 columns 当作横轴标签。
        # 例如 columns=["A", "B"], data=[34, 21] 会变成：
        # index: A, B；value: 34, 21。
        if columns and len(columns) == len(data):
            df_data = pd.DataFrame({"value": data}, index=pd.Index(columns, name="name"))
        else:
            # 如果 columns 和 data 对不上，就只保留数值列，避免程序崩溃。
            df_data = pd.DataFrame({"value": data})

    # 情况 3：data 是二维列表，例如 [["A", 34], ["B", 21]]。
    # 这种格式可以正常按 columns 创建 DataFrame。
    else:
        df_data = pd.DataFrame(data, columns=columns or None)

        # 如果第一列是类别、时间、横轴等字段，就把它设置为索引。
        # 这样 Streamlit 画图时会把第一列当作横轴，而不是普通数值列。
        if columns and columns[0] in df_data.columns:
            df_data.set_index(columns[0], inplace=True)

    return df_data


def get_chart_axis_labels(input_data, df_data):
    columns = input_data.get("columns", [])

    # 优先使用 AI 明确返回的横轴、纵轴名称。
    x_label = input_data.get("x_label")
    y_label = input_data.get("y_label")

    # 如果 AI 没有返回轴名称，就根据 columns 和 DataFrame 自动推断。
    if not x_label:
        if columns:
            x_label = columns[0]
        elif df_data.index.name:
            x_label = df_data.index.name

    if not y_label:
        if len(columns) >= 2:
            y_label = columns[1]
        elif len(df_data.columns) > 0:
            y_label = df_data.columns[0]

    return x_label, y_label


def create_chart(input_data, chart_type):
    df_data = build_chart_dataframe(input_data)
    if df_data.empty:
        st.warning("图表数据为空，无法绘制。")
        return
    x_label, y_label = get_chart_axis_labels(input_data, df_data)
    if chart_type == "bar":
        st.bar_chart(df_data, x_label=x_label, y_label=y_label)
    if chart_type == "line":
        st.line_chart(df_data, x_label=x_label, y_label=y_label)
    if chart_type == "scatter":
        st.scatter_chart(df_data, x_label=x_label, y_label=y_label)
with st.sidebar:
    openai_api_key=st.text_input("请输入OpenAI API密匙",type="password")
    st.markdown("[获取OpenAI API key](https://xcode.best)")
data = st.file_uploader("上传你的数据文件(CSV格式)：",type="csv")
if data:
    st.session_state["df"]=pd.read_csv(data)
    with st.expander("原始数据"):
        st.dataframe(st.session_state["df"])

query = st.text_area("请输入你关于以上表格的问题，或数据提取请求，或可视化要求(支持散点图，折线图，条形图)")
button = st.button("运行",type="primary")
if button and not openai_api_key:
    st.info("请输入你的OpenAI API密钥！")
if button and "df" not in st.session_state:
    st.info("请输入你的数据文件！")
if button and not query:
    st.info("请输入你的问题请求！")
if button and "df" in st.session_state and openai_api_key and query:
    with st.spinner("AI正在思考中，请稍等..."):
        response_dict = dataframe_agent(openai_api_key,
                                        st.session_state["df"],
                                        query)
        if "answer" in response_dict:
            st.write(response_dict["answer"])
        if "table" in response_dict:
            st.table(pd.DataFrame(response_dict["table"]["data"],columns=response_dict["table"]["columns"]))
        if "bar" in response_dict:
            create_chart(response_dict["bar"],"bar")
        if "line" in response_dict:
            create_chart(response_dict["line"],"line")
        if "scatter" in response_dict:
            create_chart(response_dict["scatter"],"scatter")
