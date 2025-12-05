# RHEP

A general Embodied AI Model structure

## 下载 + 运行方法

Please use the reset instruction to set up the project:

```bash
cd . # . can be replace by The root dir of RHEP project (where readme.md locate)
pip install -e .
```

If you use vscode, you should launch the program with:

```bash
code . # . can be replace by The root dir of RHEP project (where readme.md locate)
```

主程序接口在 `./scripts/main` 中

## 对于 RHEP 包结构总述

- REHP 包是一个Generalize的具身Agent框架。通过https API与机器人之间进行交互。核心是function call。

- REHP 的代码分三个层级：

  - `BaseModules`: 为 Module 提供统一的灵活的 API

  - `Modules`/`API`: Agent的基础模块/与环境交互的基础模块

  - `Agents`: 由多个 `Modules` 组成的 Agent 模块。通过Agent模块之间的配合实现长期记忆Agent

- REHP 包分几个子模块：

  - Agents: 这个模块是高级 Agent 模块。比如 Actor-Critic Agent模块，Memory Agent 模块。
  
  - API： 这个模块负责和后端沟通。包括 **函数调用定义**, **函数调用定义处理**， **接受环境信息的 Env**

  - Datas: 负责 log
  
  - BaseModules: API 格式
  
  - Modules: 基础Agent模块

  - utils: 实用模块

  - templates: Prompt 与其格式

## BaseModules 与其设计逻辑

- BaseModule 提供通用 API，以提升代码复用率

### agent_general 的使用方法

- `agent_general` 是基础的模型 API 调用方法。由于我们使用异步调用，我们只需要知道主接口是 `GeneralAsyncAgent` 就行。

- `GeneralAsyncAgent` 分为以下几个方法：

  - `assemble_prompt`: 这是一个构造多模态 Agent prompt 的方法。与 utils 中的 `render template` 函数配合，将输入信息整理成 `template` 的格式

  - `async_create_completion`: 使用 `langchain-openai` 包进行函数调用。**这个是 agent_general 的主要方法！**


#### assemble_prompt API 与注意事项

- 该函数的params列表为:

  - params: Dict[str, Any]。key 是 `template` 中的同名参数，value 是这个输入参数的具体值。比如说 template 中有一个 `{{test}}` 字段，那么我们就会提取 `params` 中的同名 key，然后将 `{{test}}` 替换成对应 value （详见 `template` 相关章节）。

  - image_paths : List。image_path 是一个列表，列表中是想要传入的图片路径 **或base64值**（支持多图）

  - base64_image : bool。base64_image 表示传入 的 path 是否为 `base64` 值，如果不是需要转换。

  - image_type : 图片类型。所有图片必须是同一类型。这个应该好理解

- 该函数的输出：就是转换为 OpenAI 标准格式的 prompt

- 该函数有什么注意点？

  - 我们会将 prompt 分为三个部分：

  - `system prompt`: 用于提供指示

  - `user prompt`: 用于提供输入信息（包括记忆）

#### async_create_completion 使用方法

- 设计上我们的使用方法是： **首先继承 `GeneralAsyncAgent` 类，然后定义一个主 API，这个 API 里面调用继承的 `async_create_completion`。然后定义的主 API 中还可以做一些输入的 preprocess 和 postprocess**

- 代表用例： `Actor`, `Critic`, `StepSumarizer`, `ShortTermMemory.BufferSummarizer`

### BaseEnv 与其设计逻辑

- BaseEnv 是环境接口，继承了 `gymnasium.env` 类。一共有三个方法

- `render`: 获取当前截图/视频

- `step`: 输入动作(对于Voyager类型就是输入一个函数)， 输出当前图片 （`render`）和其他 information。格式为:
  - img: 图片
  - score: 分数
  - done: 是否完成
  - truncated: 是否截断？（达到最大值）
  - info: dict，返回其他相关信息

- `reset`: 初始化，返回 img 与 info。与正常强化学习reset类似

- `__init__`: 环境初始化，传入参数：

  - `base64_image`: 如果是 True，则直接返回 base64 格式的图片。如果为 False，则需要保存后返回图片路径
  
  - `image_save_path`: `base64_image = False` 时才会用上 ，一般不需要管他

- 标准用例：`API.Env`

- Env 使用例：`MainOmni.py`

### BaseFunction 与其设计逻辑

- `BaseFunction` 有且只有一种用法。就是将 `API.API` 中的 Action Function 读取出来。详见 `API.py` 章节

- 他的核心是 `get_function_infos`。能将 `API.API` 中的信息提取出来。

#### API 信息提取格式

- 这里展示了 **API document string 格式与后续提取给 LLM 的 prompt 格式**

- 首先， API document string 格式应该是：

```python
def release_to(robot, object, placeable_object) -> str:
    """
    <Description>
    `robot` release `object`. Put the object on other object that can handle it such as put object on table or in refrigerator. Besides, throw into the trash_can can also done by calling "release_to  `trash_can`".
    </Description>
    <Params>
    robot: Which robot to release the object on its hand. (robot_1/robot_2)
    object: A string, the name of the object you want to release (must be objects that you have taked!)
    placeable_object: Objects that robot can put object on. e.g., table, sink, oven etc.
    </Params>
    """
    ...
```

- `<description> </description>` 中间是该函数使用方法的解释

- `<params> </params>` 中间是每个参数与其对应的description

- 我们会分别读取两个 tag 中间包围的信息，最后返回为一个 dictionary:

```json
{
    "function_expression": "release_to(robot, object, placeable_object)", // 自动读取函数名
    "description": "...", // `<description> </description> 中间包裹的 string
    "params": "..." // `<params> </params>` 中间包裹的 string
}
```

- 最后传给 LLM 的是 `List[Dict]`。把所有 API 都以以上格式传给大模型

### BaseFunctionManager 与其设计逻辑

- 这个模块是专门设计用于实现 **Voyager-like** 函数库的

- 这个模块负责处理函数的存储与相互调用。

- 使用方法详见 `scripts/tests/TestFunctionAgent`

- 我们暂时不会使用这个模块

### Base Memory 与其设计逻辑

- 我们将 Memory 分为三大块:

  - `MemoryManager`: 是一个大模型，负责增删改（update）
  - `Memory`: 记忆库本身。负责以一定格式储存 `MemoryManager` 记录的信息 (包括遗忘机制！)
  - `Aggregator`: 负责整合记忆库中提取的片段。**是一个 rule-base string 处理函数。使用 rule-base 的原因是省时间！**

- `BaseMemory`: 是基础的 Memory 模块，需要实现：

  - `need_update`: 返回这个Memory是否需要更新（比如overflow形式的Memory）
  - `update`: 更新（具体输入API可以有不同）
  - `retrieve`: retrieve（需要输入query）

- 具体使用例： `ShortTermMemory`

### BaseAggregator 与其设计逻辑

- 输入 info（retrieve 的信息），输出 rule-base 整理后的信息（由于这个时间不久，所以直接不需要并行化）

## Modules 中的重点 API

- `Actor.py`

- `Critic.py`

- `QueryGenerator.py`

- `ShortTermMemory.py`

- `StepSumarizer.py`

### Actor 与 Critic

Actor 与 Critic 共用一套输出框架。继承自 `BaseModules.agent_general.GeneralAsyncAgent`

- Actor:
  
  - 输入： params, 这个params就是一个dictionary。输入 dictionary 的 key 与 prompt user 部分中用 `{{}}` 框起来的param名称一一对应。我们会自动将这个 prompt 与 key 相同的部分替换成 输入 params 的 value 从而达到“输入信息” 的作用。这个设定和 critic 相同
  
  - 输出：

    - subgoal: 模型输出的 subgoal, 他的下一步目标是什么
    - plan: 模型输出的规划
    - prompt: user prompt, 用于 logging
    - returned string，用于 logging（llm 的返回原始 string）

- Critic 类似，只不过前两个输出不同

  - Action Suitability： action 是否合适
  - Feedback: 对于如何改进的 insight

### Memory 模块使用样例 -- 以 `ShortTermMemory.py` 为例

- 每个完整的 Memory 都应该包括至少三个模块。以 `ShortTermMemory.py` 为例，我们包括了：

  - `ShortTermMemoryAggregator`
  - `BufferSummarizer`
  - `ShortTermMemory`

#### ShortTermMemoryAggregator

- 这个是一个 rule-base 的将提取的信息整合成单个string的模块，API有：

  - `aggregate(info: list) -> str`。将提取的list整合成一个string (注意，对于其他模块，**输出一定是str，但是输入不一定是 list！这个是内部API。**)

#### BufferSummarizer

- 这是一个 vlm/llm-base 的模块，**负责更新记忆**。做法是：
  
  - 首先，我们只进行**局部更新**。即我们的更新仅仅在 **提取的信息** 范围内进行修改。
  - 其次，我们仅通过一次 llm 推理来实现记忆更新。

- API 将只是内部API。格式只是参考。

  - `async def summarizer(self, params, image_paths, base64_image, image_type)`
  - 和Actor，Critic一样，我们的 summarizer也是通过 params输入信息的。params 可以包括：
    - 上一次提取的信息
    - 当前 observation
    - 当前 short-term memory


#### ShortTermMemory

- `def need_update(self) -> bool`: 根据信息判断是否需要 Update （short-term memory 中并不需要外部输入信息，其他memory也尽可能不要！）

- `async def update(self, infos : dict[str]) -> bool`: 更新记忆，会调用 `BufferSummarizer`。输入的infos是dictionary
  
  - `infos`: 所有 available 的 information，各取所需即可。**key是名称，对应的 str 就是我想计入的 information**
  
  - **注意, 长期记忆中我们需要之前 retrieve 的信息判断有哪些memory需要更新，所以你需要记住retrieve出来的信息。在 retrieve 函数中记录即可（用一个成员变量记忆）**

- `async def retrieve(self, queries : dict[str]) -> str`

  - API 设计逻辑和 update 类似，输入对所有记忆模块都是统一的dictionary。key 是memory的名称（当然也可以是其他的名称，这个我们可以后续约定）。然后各取所需即可。