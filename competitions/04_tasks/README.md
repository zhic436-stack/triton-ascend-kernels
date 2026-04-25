# 社区任务 2026

## 任务介绍
社区任务 2026 是由 Ascend 开源社区发起的年度算子开发任务，面向所有开源贡献者，旨在推动昇腾 AI 生态建设，鼓励开发者参与算子开发与贡献。

## 目录结构
```
01_community-task/
└── 2026                                  # 2026年任务归档
    ├── docs/                             # 任务书目录
    │   └── README.md                     # 任务列表说明
    ├── resources/                        # 开发资源
    └── tasklists/                        # 任务列表
README.md                                 # 本文档
```

### 算子任务目录结构
每个算子任务由贡献者创建，目录结构如下：
```
{算子任务编号}-{算子名称}/
└── {TeamName}/                           # 团队提交目录（实际团队名）
    ├── docs/                             # 文档目录
    │   ├── VerificationReport.xlsx       # 测试自验证报告
    │   └── design.md                     # 设计文档
    ├── kernel/                           # Kernel实现
    ├── tests/                            # 测试用例
    └── README.md                         # 算子说明
```

## 任务列表
参考 `docs/` 目录下的 README.md 文件，选择感兴趣的算子任务认领。

## 参与方式

### 1. 认领任务
在社区任务讨论区认领感兴趣的算子任务：https://gitcode.com/org/cann/discussions/22

### 2. 创建提交目录
以您的团队名称`TeamName` 为名创建提交目录。

### 3. 输出设计文档
参考[算子设计文档模板](https://cann-op.obs.cn-north-4.myhuaweicloud.com/triton_file/XXX%E7%AE%97%E5%AD%90%E8%AE%BE%E8%AE%A1%E6%96%B9%E6%A1%88.docx)，完成算子设计文档。
提交设计文档到对应算子目录的 `docs/` 下，文件名为 `design.md`，评审并合入。

### 4. 开发算子
按照目录结构要求开发算子：
- `docs/`：文档
- `kernel/`：Kernel 实现
- `tests/`：测试用例

### 4. 提交作品
完成开发后，提交 Pull Request 到任务书对应仓。

## 提交规范

### 目录结构要求
每个算子提交目录参考上述算子任务目录结构。

### 文档要求
算子设计文档通过华为评审；README 文档、测试用例文档内容完整、规范，可清晰指导算子使用与测试。

### 代码要求
- 遵循 Triton 编码规范
- 提供完整的测试用例
- 确保精度和性能达标

## 联系方式
- **Issue 反馈**：https://gitcode.com/Ascend/triton-ascend/issues


