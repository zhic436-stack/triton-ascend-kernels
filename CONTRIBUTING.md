# 贡献指南

本项目欢迎广大开发者体验并参与贡献。在参与社区贡献之前，请参考[Ascend社区协作指南](https://gitcode.com/Ascend/community/blob/master/docs/role-guidance.md)了解行为准则，进行CLA协议签署，了解贡献流程。

## 环境配置
基于Ascend平台开发triton算子时，需配置triton-ascend的开发环境。请参考[triton-ascend安装指南](https://gitcode.com/Ascend/triton-ascend/blob/master/docs/sources/getting-started/installation.md)安装triton-ascend及对应的依赖软件包。

## 代码开发

添加新 Kernel：
- 添加新的Kernel实现到 `src/triton_ascend_kernels/`，依据Kernel属性分类存放。
- 添加单元测试用例到 `tests/`目录下，依据Kernel属性分类存放， 注意，测试用例文件名需以`test_`开头。
- 添加性能测试用例到 `benchmark/`目录下， 依据Kernel属性分类存放，注意，测试用例文件名需以`benchmark_`开头。

## 编译构建

在项目根目录下执行以下命令构建whl包：
```
pip install build
python3 -m build
```

## 测试验证

在项目根目录下执行以下命令进行测试验证：

```shell
# 以可编辑模式安装triton-ascend-kernels包
pip install -e .'[dev]'
# 执行全量测试用例（涵盖tests目录和benchmark目录下的全部用例）
pytest -n 16
# 执行单个测试用例（以tests/gemm/test_matmul.py为例）
pytest tests/gemm/test_matmmul.py
```

### 性能要求
benchmark 对应用例所有 shape 要求通过， 算子代码要求修改为昇腾亲和适配后的代码且性能要求达标再上库，性能要求按照torch标杆分两种：
- 如果标杆性能属于小算子拼接， triton对应算子性能必须为标杆的 `1.0X` 以上
- 如果标杆性能属于融合算子，triton对应算子性能必须为 `0.7X NV` 以上

## PR提交
### pre-commit
提交代码前，使用 pre-commit 工具在执行`git commit`前自动运行一系列检查或格式化操作，以保证代码质量、一致性和规范性。
```
pip install pre-commit
pre-commit run --all-files
```
