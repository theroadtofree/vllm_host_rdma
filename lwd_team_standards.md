# LWD 团队规范：流程与评审

> 本文件从 `AGENTS.md` 的团队规范区原样拆分，仅用于控制根文件长度；规范内容仅由 committer 通过评审维护。

<!-- ================ TEAM STANDARDS (BEGIN) ================ -->

## (分布式推理) 代码规范与团队规范

### 1. 基本信息

- **PR 登记表**: [PR登记表](https://onebox.huawei.com/v/5df49d10f60ca9174a522758f023c6c7?type=0&sheet=PR%E7%99%BB%E8%AE%B0%E8%A1%A8)
- **检视会议**: 每周四下午 16:00~17:00
- **会议内容**: 逐条过登记表中待评审的 PR; 有分歧的当场讨论定论; 不能到场的提前在登记表留言

### 2. 合入规范

1. 必须committer评审后再合入。
2. 提pr需要使用pr模板
   - 验证报告
   - 通过CI
   - 至少 1 名 committer Approve

### 3. Commit 风格

示例:

```text
feat(lwd): add support for xxx

feat(npu): add flash attention support for Ascend CANN
perf: avoid CPU-NPU sync in attention computation
```

常用标签: `feat` / `fix` / `perf` / `refactor` / `docs` / `test` / `ci` / `chore`

规则:

- 我们使用`(lwd)`
- ***建议让编写代码的那个agent session起草commit message***
- 用祈使句, 不限制长度, 有意放宽 conventional commits 的 50/72 字符惯例
- commit按照功能划分; 一个 commit 只做一件事
- 分散的commit要合并
- commit 语言: 英文

### 4. PR 标签

```text
[Bugfix][Lwd] fix xxx sync problem

[Bugfix][KV Offload] fix kernel budget
[Perf][ROCm][Kernel] improve MoE
```

**类型标签**:

- `[Bugfix]`、`[Feature]`、`[Perf]`、`[Refactor]`: 代码变更
- `[CI]` 或 `[CI/Build]`、`[Test]`、`[Doc]` 或 `[Docs]`: 项目基础设施、测试和文档
- `[Misc]`: 其他类型标签都不合适时

**范围标签**:

- 代码库主要区域:`[Model]`、`[Frontend]`、`[Rust Frontend]`、`[Core]`、`[Kernel]`
- 高频变更子系统: `[MRV2]`、`[Attention]`、`[Multimodal]`、`[Quantization]`、`[MoE]`、`[Spec Decode]`、`[LoRA]`、`[KV Connector]`、`[KV Offload]`

规则:

- 我们使用`[Lwd]`
- 建议使用gh工具提pr
- **紧急合入且没有跑 CI 的, 必须打 `no-test` label**

### 5. PR 模板 (可以保留中文; commit仍然要英文)

```markdown
# 方案 (复杂的需要方案架构图, 不复杂的不需要)

# 评审截图 (涉及外部的需要评审, 不涉及的不需要)

# 修改影响 (类似代码注释的功能, 建议补充, 方便回忆意图)

# 测试结果

## 命令
<!-- 运行命令 -->

## 修改前
<!-- 截图 -->

## 修改后
<!-- 截图 -->

# Checklist
- [ ] 实现全面, 功能完备 -- 需要人看!
- [ ] 避免 if-else 堆叠: 公共流程抽象为基类, 差异流程用子类继承承载 -- 需要人看!
- [ ] 模块间隔离: 模块间依赖要少, 要高内聚, 避免改动一个模块影响无关模块 -- 需要人看!
- [ ] 性能敏感路径要评估性能影响 -- 需要人看!
- [ ] 命名要清晰 -- 需要人看!

- [ ] PR描述说明要清晰, 完备
- [ ] PR要有自验证报告, 和测试截图
- [ ] vllm 和 vllm-ascend 的 PR 描述中要互相贴关联链接

- [ ] bugfix需要补充回归测试
- [ ] CI 已通过, 否则打`no-test`标签

- [ ] 避免侵入式修改, 不要使用patch
- [ ] fail-fast, 避免往下传递异常情况
- [ ] 类型标注要全面
- [ ] 函数职责要单一
- [ ] 注释不要冗余
- [ ] 公共函数要提取
- [ ] 检查魔法数字
- [ ] 没做完的地方是否有TODO注释
- [ ] 使用英文, 不要使用中文
- [ ] 测试是否覆盖失败分支
- [ ] 逻辑性比较强的有业务逻辑需要ut. 初始化等代码不需要测试.

```

### 6. RFC

大的架构修改一般都有设计文档; 这种修改要新建一个 issue(RFC) , 在issue里附上设计文档, 并说明思路:

- **触发条件**: 架构性修改超过 500 LOC(不含 kernel/data/config/test)
- RFC 内容建议: 背景与动机、方案设计(含图)、备选方案对比、影响面
- 对应 PR 必须关联 RFC issue

参考:
<https://github.com/vllm-project/vllm-ascend/issues/2470>
`[RFC]: Proposal for Optimizing KVCache Transfer via Layer-wise Strategy in Disaggregation
 #2470`

<!-- ================ TEAM STANDARDS (END) ================ -->
