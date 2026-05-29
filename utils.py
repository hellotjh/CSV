# json 是 Python 自带的标准库，用来处理 JSON 字符串。
# 这里主要用它做两件事：
# 1. 把 Python 字典 dict 转成 JSON 字符串，方便发给大模型或返回给前端。
# 2. 把大模型返回的 JSON 字符串解析成 Python 字典。
import json
import time
# os 是 Python 自带的标准库，用来读取系统环境变量。
# 这里用 os.environ.get("OPENAI-API-KEY") 获取你电脑里配置的 API Key。
import os

# Any 是类型注解，表示“任意类型”。
# 它不影响代码运行，只是让代码更容易读，也方便编辑器提示。
from typing import Any

# pandas 是 Python 里最常用的数据分析库。
# pd 是 pandas 的常见别名，几乎所有 pandas 教程都会这样写。
import pandas as pd

# create_agent 是 LangChain 新版创建 agent 的入口。
# agent 可以理解为“会自己决定是否调用工具的大模型助手”。
from langchain.agents import create_agent

# tool 装饰器可以把普通 Python 函数包装成 LangChain 工具。
# 被 @tool 包装后的函数，大模型就可以在需要时调用它。
from langchain_core.tools import tool

# ChatOpenAI 是 LangChain 提供的 OpenAI 兼容聊天模型封装。
# 你的接口 base_url 是 https://xcode.best/v1，所以这里仍然可以用 ChatOpenAI。
from langchain_openai import ChatOpenAI


# SYSTEM_PROMPT 是“系统提示词”。
# 它的作用是告诉大模型：
# 1. 你现在扮演什么角色。
# 2. 你可以做什么。
# 3. 最终应该按什么格式回答。
#
# 这段提示词非常重要，因为我们希望最终结果是 JSON。
# 如果不明确要求 JSON，大模型可能会返回普通中文文本、Markdown、代码块等格式，
# 这样后面的 json.loads 就容易解析失败。
SYSTEM_PROMPT = """
你是一位数据分析助手，你需要根据用户的问题分析 pandas DataFrame。

你可以使用工具查看数据概况、列名、样例数据，也可以运行只读的 pandas 分析代码。
最终答案必须只返回一个合法 JSON 对象，不要返回 Markdown，不要使用代码块。

返回格式：
1. 文字答案：{"answer": "<你的答案写在这里>"}
2. 表格：{"table": {"columns": ["column1", "column2"], "data": [[value1, value2]]}}
3. 条形图：{"bar": {"columns": ["类别", "数值"], "data": [["A", 34], ["B", 21]], "x_label": "类别", "y_label": "数值"}}
4. 折线图：{"line": {"columns": ["时间", "数值"], "data": [["2026-01", 34], ["2026-02", 21]], "x_label": "时间", "y_label": "数值"}}
5. 散点图：{"scatter": {"columns": ["横轴", "纵轴"], "data": [[10, 34], [20, 21]], "x_label": "横轴", "y_label": "纵轴"}}

注意：
- 只支持 "bar"、"line"、"scatter" 三种图表。
- 图表的 data 必须是二维数组，每一行对应一个点或一个柱子，不要写成 "data": [34, 21] 这种一维数组。
- 图表必须包含 "x_label" 和 "y_label"，分别表示横轴名称和纵轴名称。
- JSON 里的字符串必须使用双引号。
- 如果当前数据缺少回答问题所需的字段，请直接说明缺少哪个字段。
"""
def parse_agent_output(output: Any) -> dict[str, Any]:
    """
    把 agent 的最终输出转换成 Python 字典。
    为什么需要这个函数？
    因为我们希望 dataframe_agent 最终返回的是 dict，例如：
        {"answer": "数据共有 1459 行、80 列。"}

    但是大模型返回的内容有时可能是字符串：
        '{"answer": "数据共有 1459 行、80 列。"}'

    甚至有时可能会夹杂一些额外文字：
        '最终答案：{"answer": "数据共有 1459 行、80 列。"}'

    所以这里做了几层兼容处理，让程序不容易因为格式小问题直接崩溃。
    """

    # 如果 output 本来就是字典，说明已经是我们想要的格式，直接返回即可。
    if isinstance(output, dict):
        return output

    # 把 output 转成字符串，并去掉首尾空格、换行符。
    # str(output) 可以避免 output 是 None、数字等类型时直接报错。
    text = str(output).strip()

    # 如果大模型没有返回任何内容，给一个固定的 JSON 结果。
    if not text:
        return {"answer": "模型没有返回有效结果，请检查问题是否能从当前数据中回答。"}

    # 第一种尝试：假设 text 本身就是标准 JSON 字符串。
    # 例如：'{"answer": "你好"}'
    try:
        return json.loads(text)

    # 如果不是合法 JSON，json.loads 会抛出 JSONDecodeError。
    # 这里捕获异常，不让程序直接停止。
    except json.JSONDecodeError:
        # 第二种尝试：从文本中找到第一个 { 和最后一个 }，
        # 只截取中间部分再尝试解析。
        #
        # 例如：
        # text = '最终答案：{"answer": "你好"}'
        # 截取后就是 '{"answer": "你好"}'
        start = text.find("{")
        end = text.rfind("}")

        # start != -1 表示找到了 {
        # end != -1 表示找到了 }
        # start < end 表示大括号顺序是正常的
        if start != -1 and end != -1 and start < end:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                # 如果截取出来的内容仍然不是合法 JSON，就继续往下走。
                pass

    # 最后的兜底方案：
    # 如果怎么都解析不成 JSON，就把原始文本放进 answer 字段里返回。
    # 这样至少函数仍然返回 dict，不会让调用方崩溃。
    return {"answer": text}


def get_agent_text(response: dict[str, Any]) -> str:
    """
    从 LangChain agent 的响应中提取最后一条消息文本。

    新版 create_agent 返回的 response 通常长这样：
        {
            "messages": [
                第一条消息,
                第二条消息,
                最后一条消息
            ]
        }

    我们真正需要的是最后一条消息里的 content，
    因为它通常就是 agent 给用户的最终回答。
    """

    # 从 response 里取 messages。
    # 如果没有 messages，就用空列表 []，避免 KeyError。
    messages = response.get("messages", [])

    # 如果 messages 是空的，说明没有可提取的内容，返回空字符串。
    if not messages:
        return ""

    # 取最后一条消息的 content。
    # messages[-1] 表示列表里的最后一个元素。
    content = messages[-1].content

    # 大多数情况下，content 是普通字符串，直接返回即可。
    if isinstance(content, str):
        return content

    # 有些模型或接口会把 content 返回成列表。
    # 例如：
    # [
    #     {"type": "text", "text": "..."}
    # ]
    # 所以这里也做兼容处理。
    if isinstance(content, list):
        parts = []

        # 遍历列表里的每一段内容。
        for item in content:
            # 如果 item 是字典，并且 type 是 text，就取它的 text 字段。
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))

            # 如果 item 本身就是字符串，也保留下来。
            elif isinstance(item, str):
                parts.append(item)

        # 用换行把多段文本拼成一个字符串。
        return "\n".join(parts)

    # 如果 content 是其他少见类型，就强制转成字符串返回。
    return str(content)


def dataframe_agent(openai_api_key, df, query):
    """
    这个函数是整个文件最核心的函数。

    参数说明：
    - openai_api_key：你的 API Key。
    - df：pandas 读取出来的 DataFrame，也就是表格数据。
    - query：用户的问题，例如 "数据里出现了多少数据量？"

    返回值：
    - Python 字典 dict，例如：
      {"answer": "数据共有 1459 行、80 列。"}

    整体流程：
    1. 创建聊天模型 model。
    2. 定义几个可以操作 df 的工具。
    3. 用 create_agent 创建新版 LangChain agent。
    4. 把用户问题交给 agent。
    5. 从 agent 响应中提取文本。
    6. 把文本解析成 dict 后返回。
    """

    # 创建大模型对象。
    # ChatOpenAI 不一定只能连接 OpenAI 官方接口；
    # 只要你的服务兼容 OpenAI API 格式，就可以通过 base_url 指过去。
    model = ChatOpenAI(
        # API Key，用来认证你的请求。
        api_key=openai_api_key,

        # 你的模型服务地址。
        # 如果你使用 OpenAI 官方接口，通常不需要写 base_url。
        # 你这里使用的是第三方兼容接口，所以保留这个地址。
        base_url="https://xcode.best/v1",

        # 模型名称。
        # 这里沿用你原来代码里的 gpt-5.5。
        model="gpt-5.5",

        # temperature 控制回答随机性。
        # 0 表示尽量稳定、确定，适合数据分析场景。
        temperature=0,
    )

    # @tool 会把下面这个普通函数变成一个 LangChain 工具。
    # 大模型在需要了解数据整体情况时，可以调用这个工具。
    @tool
    def dataframe_overview() -> str:
        """返回 DataFrame 的行数、列数、列名和每列数据类型。"""

        # df.shape 是一个元组，例如 (1459, 80)。
        # 第一个数字是行数，第二个数字是列数。
        #
        # df.columns.tolist() 可以拿到所有列名。
        #
        # df.dtypes 可以拿到每一列的数据类型，
        # 比如 int64、float64、object 等。
        overview = {
            "shape": list(df.shape),
            "columns": df.columns.tolist(),
            "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        }

        # 工具的返回值一般用字符串。
        # json.dumps 会把 Python 字典转成 JSON 字符串。
        #
        # ensure_ascii=False 表示中文不要转成 \u4f60 这种编码，
        # 这样返回内容更容易看懂。
        return json.dumps(overview, ensure_ascii=False)

    # 这个工具用于查看前几行数据。
    # 当用户问“这份数据大概是什么样的”时，模型可能会调用它。
    @tool
    def dataframe_head(rows: int = 5) -> str:
        """返回 DataFrame 前几行数据，rows 最大为 20。"""

        # 限制 rows 的范围，避免一次返回太多数据。
        # max(1, ...) 保证至少返回 1 行。
        # min(rows, 20) 保证最多返回 20 行。
        rows = max(1, min(rows, 20))

        # df.head(rows) 获取前 rows 行。
        # where(pd.notna(...), None) 把 NaN 替换成 None。
        # 这样转 JSON 时更友好。
        #
        # to_dict(orient="records") 会把表格转成这种格式：
        # [
        #     {"列1": 值1, "列2": 值2},
        #     {"列1": 值3, "列2": 值4}
        # ]
        data = df.head(rows).where(pd.notna(df.head(rows)), None).to_dict(orient="records")

        # default=str 表示遇到无法直接 JSON 序列化的对象时，转成字符串。
        return json.dumps(data, ensure_ascii=False, default=str)

    # 这个工具最灵活：允许模型运行一小段 pandas 表达式。
    # 例如：
    # - df["LotArea"].max()
    # - df.shape
    # - df["Neighborhood"].value_counts().head(10)
    #
    # 注意：这里使用 eval，所以一定要做限制。
    # 当前代码已经做了一些基础限制，并且使用 df.copy() 避免修改原始 df。
    # 但它仍然只适合本地学习和可信环境，不建议直接暴露给陌生用户使用。
    @tool
    def run_dataframe_code(code: str) -> str:
        """
        运行只读 pandas 分析代码。
        代码中可以使用变量 df 和 pd，最后一行表达式会作为结果返回。
        不允许 import、open、exec、eval、文件操作或修改 df。
        示例：df["SalePrice"].max()
        """

        # 这些关键词代表比较危险或不适合的操作。
        # 如果模型生成的代码里包含这些词，就拒绝执行。
        blocked_words = [
            "import",
            "open",
            "exec",
            "eval",
            "__",
            "read_",
            "to_",
            "drop",
            "del ",
            "os.",
            "sys.",
            "subprocess",
        ]

        # any(...) 表示只要有任意一个禁用词出现在 code 里，就返回 True。
        if any(word in code for word in blocked_words):
            return json.dumps({"error": "代码包含不允许的操作。"}, ensure_ascii=False)

        try:
            # eval 会执行一个 Python 表达式，并返回表达式的结果。
            #
            # 第一个参数 code：
            #   模型想执行的 pandas 表达式。
            #
            # 第二个参数 {"__builtins__": {}}：
            #   禁用 Python 内置函数，减少危险操作。
            #
            # 第三个参数 {"df": df.copy(), "pd": pd}：
            #   只给代码提供 df 和 pd 两个变量。
            #   df.copy() 是复制一份数据，避免修改原始 df。
            result = eval(code, {"__builtins__": {}}, {"df": df.copy(), "pd": pd})

        except Exception as exc:
            # 如果执行代码时报错，把错误信息返回给模型。
            # 例如列不存在时，可能会返回：
            # {"error": "'SalePrice'"}
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

        # 如果结果是 DataFrame，不能直接 json.dumps。
        # 需要先转成 records 形式的列表。
        if isinstance(result, pd.DataFrame):
            result = result.where(pd.notna(result), None).to_dict(orient="records")

        # 如果结果是 Series，也需要转成普通字典。
        elif isinstance(result, pd.Series):
            result = result.where(pd.notna(result), None).to_dict()

        # pandas/numpy 里的单个数值有时不是普通 Python int/float，
        # 比如 numpy.int64。
        # 它们通常有 .item() 方法，可以转成普通 Python 数值。
        elif hasattr(result, "item"):
            result = result.item()

        # 最终把执行结果包装成 JSON 字符串返回给大模型。
        return json.dumps({"result": result}, ensure_ascii=False, default=str)

    # 创建新版 LangChain agent。
    #
    # model：
    #   上面创建的聊天模型。
    #
    # tools：
    #   允许 agent 调用的工具列表。
    #   agent 会根据用户问题，自己判断该调用哪个工具。
    #
    # system_prompt：
    #   系统提示词，用来约束 agent 的角色和最终输出格式。
    agent = create_agent(
        model=model,
        tools=[dataframe_overview, dataframe_head, run_dataframe_code],
        system_prompt=SYSTEM_PROMPT,
    )

    # 调用 agent。
    # 新版 LangChain agent 使用 messages 格式输入，
    # 这和 OpenAI Chat API 的格式类似。
    #
    # role="user" 表示这条消息来自用户。
    # content=query 表示用户问题的具体内容。
    response = agent.invoke({"messages": [{"role": "user", "content": query}]})

    # get_agent_text(response)：
    #   从 agent 的复杂返回结果里拿到最终文本。
    #
    # parse_agent_output(...)：
    #   把最终文本解析成 Python 字典。
    return parse_agent_output(get_agent_text(response))


# 这段代码只有在你直接运行 utils.py 时才会执行。
# 如果别的文件 import utils.py，这段不会执行。
#
# 这是 Python 常见写法，用来区分：
# 1. 当前文件是被直接运行。
# 2. 当前文件是被其他文件导入。
if __name__ == "__main__":
    time.time()
    # 用 pandas 读取当前目录下的 CSV 文件。
    # 读取后，df 就是一个 DataFrame，可以理解为 Python 里的表格。
    df = pd.read_csv("house_prices_test.csv")

    # 调用上面写好的 dataframe_agent 函数。
    #
    # os.environ.get("OPENAI-API-KEY")：
    #   从系统环境变量中读取 API Key。
    #
    # df：
    #   刚刚读取的 CSV 数据。
    #
    # "数据里出现了多少数据量？"：
    #   你想问数据的问题。
    result = dataframe_agent(os.environ.get("OPENAI-API-KEY"), df, "分析该数据集")
    # 打印最终结果。
    print(result)
