# LWD 团队规范：代码与提交

> 本文件从 `AGENTS.md` 的团队规范区原样拆分，仅用于控制根文件长度；规范内容仅由 committer 通过评审维护。

## 代码与提交

<!-- ================ TEAM STANDARDS (BEGIN) ================ -->
### 7. 代码规范

#### 7.1 工具链

- 统一使用 uv 管理与运行
- 统一使用 ruff 格式化与 lint, 必须安装 VSCode ruff插件
- ruff 配置需要与上游 vllm 保持一致. (效果待测试)
- 提交前需要运行precommit hook
- 测试和分发使用docker

```bash
uv tool install pre-commit
pre-commit install

ruff check
ruff format
```

#### 7.2 类型标注

- 函数签名必须标注参数与返回类型
- 签名需要细化, 避免只写一个Callable, Dict, 过于宽泛的
- 有能力的可以使用@overload增加对于None等边界条件的静态检查

```python
# wrong
def register_failure_callback(self, callback: Callable):

# right
FailureCallback = Callable[[], None]
def register_failure_callback(self, callback: FailureCallback):

# @overload
@overload
def convert_tokens_to_ids(self, tokens: str) -> int: ...

@overload
def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]: ...

def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int]:

```

#### 7.3 import

- import 放文件开头; 例外情况(循环依赖、可选依赖、延迟导入优化)不需要
- 注意: ruff 格式化无法将 import 放到文件开头

#### 7.4 魔法数字

- 避免魔法数字, 提取为常量
- 例外: 魔法数字比变量名更清晰时可以保留 (按照品味来)

#### 7.5 命名 / 文件组织 / 函数设计

- 遵循 Python 官方规范(PEP 8)
- 描述性命名: 名字描述**功能**, 不描述实现细节
- 保持代码好味道. 注意编码风格, 类型注释, 公共函数要提取
- 开发时要同时进行代码微重构
- 命名风格要一致: 类、函数、变量命名的前缀统一: Lwd（layerwise_disaggregated）, LwdEdge、LwdCloud.
- 类名使用lwd开头, 新增文件包在lwd路径下面
- 尽量保持非侵入式修改
- 函数行数尽量不要超100行, 函数职责要单一
- 函数、变量命名要能清晰表达其意思, 函数入参尽量控制在5个; 函数名尽量不要太复杂, 也不要太简单导致无法表达其意思

```python
# Bad
is_deepseek_v3_r1
flag1
tmp_var

# Good
supports_dynamic_temperature
uses_speculative_decoding
```

#### 7.6 注释与 TODO

- 代码能自注释的, 不要写注释.
- 特殊场景, 关键算法、绕坑逻辑必须要有解释意图的注释, 其他简单场景不要有注释 -- 必须让用户人工审查
- 未完成项必须打 TODO 注释:`# TODO(name): 描述,关联 issue #xxx`
- 注释用英文

#### 7.7 默认不打patch

- 我们主要是在自己的代码里修改.
- 例外: 昇腾对vllm打了patch, 我们改动很小, 改动的是patch的内容, 不得不在patch内部改动, 否则没有必要.

#### 7.8 主要在 vllm 改代码, 除非是 vllm-ascend 覆写的部分(比如调度器/底层接口等)

#### 7.9 使用lwd的配置文件; 尽量不要使用环境变量

- 使用lwd的配置文件
- 特殊情况, 配置里无法重载的, 经过评审后可以使用
- vllm已存在可用的环境变量时, 尽量和社区保持一致.
- 环境变量前缀统一 `VLLM_LWD_*`
- **需要合理默认值**
- **严禁在性能关键分支读取**: 初始化时读取一次并缓存, 热路径禁止反复 `os.getenv`
- 修改配置文件时要同步维护全景图. 人工维护/ai维护. 需要示例.

#### 7.10 ***模块高内聚, 用抽象降低流程复杂度***

公共流程抽象为基类, 差异流程用子类继承承载; 主流程避免 if-else 分支堆叠, 降低流程复杂度
模块间依赖要少, 要高内聚, 避免改动一个模块影响无关模块

需要补充例子.

#### 7.11 fail-fast编码, 避免将异常情况往下传递

- 提前校验, fail-fast快速失败
- 减少错误抛出运行时异常或error日志, 仅在必要时使用

典型例子:

- lwd的类和函数内部不需要再判断是否是lwd

#### 7.12 关键分支和关键点需要info日志

- 日志使用`[LWD]`
- 后续等日志模块实现后, 要使用自己的日志模块和自己的级别

#### 7.13 要有设计文档并归档到代码仓

- 使用markdown + mermaid.
- 没有markdown要贴链接. 缺少时要提醒用户补充.

### 8. 提交流程

#### 8.1 pre-commit hook

```bash
uv tool install pre-commit
pre-commit install
```

- 运行过 pre-commit 后, commit 会自动带 signoff (DCO,上游合入必需)

#### 8.2 commit 整理

- commit 按功能分割, 同一功能的分散 commit 合并, 不同功能不得混并.
- 不要将没有整理的分散的commit提成pr合入仓库.
- 可以让 AI 辅助整理
- **注意先备份分支**:`git branch backup/<name>` 或 push 到个人远端, 防止整理翻车丢代码

#### 8.3 分支

- fork 后提 PR、不要直接 push
- 建议使用gh的官方命令行工具, 可以减少人工操作

### 9. 测试(pytest)

- 逻辑性比较强的有业务逻辑需要ut. 初始化等代码不需要测试.
- ai编写的测试大部分都很冗余.
- ***ai编写的测试必须列列表让用户审查.***
- 能不能写一个skill来写符合要求的测试

- **UT**(单元测试): 快速、聚焦单个模块
- **ST**(系统测试): 集成/端到端, 需要真实 NPU 环境
- **Nightly**(夜航): 全量回归 + 长稳

要求:

- 必须覆盖失败分支(异常、边界条件), 不能只测 happy path
- 修复回归问题时, 必须补充能复现该 bug 的测试
- 性能关键代码需要独立的性能测试(附基线对比数据)

运行示例:

```bash
# Run specific unit test file
pytest -sv tests/ut/ops/test_prepare_finalize.py

# Run specific unit test
pytest -sv tests/ut/ops/test_prepare_finalize.py::test_prepare_inputs
```

### 10. CI

主要是在线ci. 本地跑test即可.

- 目标: CI 保持在 5min 以内
- CI 如何调用 claude-bot 或其他 bot 进行代码审查？
- CI 不绿不允许合入; 紧急情况打 `no-test` 并事后补跑?

急需补充的功能:

- 检查函数行数是否超过100loc
- 检查类名使用lwd开头
- 检查新增文件在lwd路径下面
- 检查函数入参数量在5个及以下, 不符合的要列出表格写回pr评论里, 让committer确认, 确认ok即可放行
- 检查是否使用了patch
- ai-bot检查Checklist
- 超过500loc检查是否关联 RFC issue和设计文档

### 11. Committer 评审

评审重点是了解代码的修改影响, 评估功能实现是否全面, 审查代码可维护性.

- committer要负责维护pr模板和checklist. checklist要保证语言精练, 可以快速确认.
- committer要负责维护pre-commit hook和ai-bot, 将可自动审查的落地成可重复运行的.
- committer要负责将团队的隐性知识落地成agent可阅读的文档.
- committer要负责维护`.github`里的自动化工具和pr的label
- 评审测试用例对于committer的负担会比较重. 可以将重心放在代码功能上

保持合理性, 不要一刀切

### 12. 维护全景图

方便定位问题, 方便新员工上手, 方便快速定位, 方便ai定位
将隐性知识落地.

skill?
ai维护?

<!-- ================ TEAM STANDARDS (END) ================ -->
