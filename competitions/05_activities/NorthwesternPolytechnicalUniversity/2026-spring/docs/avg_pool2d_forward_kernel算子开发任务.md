# avg_pool2d_forward_kernel算子开发任务
## 任务说明
技术标签：算子开发
### 任务描述：
参考FlagGems开源的算子实现：https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/ops/avg_pool2d.py ，在昇腾NPU上使用Triton-Ascend提供的DSL实现相同功能的算子。
要求：
+ 完成算子设计文档；
+ 完成算子开发；
+ 完成算子测试任务；
+ 验收通过后将该算子提交到算子开源仓。
### 任务详情：
1. 参考开源算子实现，需实现相同功能，包含相同数据类型和相同数据格式，其中int64，double数据类型可暂不支持。
2. 精度比较需使用torch API实现相同计算逻辑，可以参考test_accuracy_avg_pool2d_forward方法：https://github.com/flagos-ai/FlagGems/blob/master/tests/test_reduction_ops.py ，算子性能要求超出torch API拼接算子性能。算子性能最高且提交时间早的PR可合入开源仓。torch的API可参考：[昇腾文档](https://www.hiascend.com/document/detail/zh/Pytorch/730/index/index.html)。
3. 算子参考实现
+ Kernel算子参考实现avg_pool2d_forward_kernel：https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/ops/avg_pool2d.py
+ 算子预处理参考实现 avg_pool2d：https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/ops/avg_pool2d.py
+ 算子标杆 torch.ops.aten.avg_pool2d：https://github.com/flagos-ai/FlagGems/blob/master/tests/test_reduction_ops.py
+ 算子测试参考实现test_accuracy_avg_pool2d_forward：https://github.com/flagos-ai/FlagGems/blob/master/tests/test_reduction_ops.py

### 测试方法
为开发者提供[pt文件](../resources/01-avg_pool2d_forward/avg_pool2d_forward_kernel.pt)、[conftest.py](../resources/utils/conftest.py) 和 [test_common.py](../resources/utils/test_common.py) 与[测试脚本](../resources/01-avg_pool2d_forward/test_avg_pool2d_forward_kernel.py)四个文件用于精度与性能测试，各文件内容如下：
+ pt 文件：输入数据与标杆输出
+ conftest.py 和 test_common.py：用于精度测试和性能测试的通用方法
+ 测试脚本：包含参考Kernel实现、精度测试的函数、性能测试的函数

开发者测试时需要先将 pt 文件、conftest.py 和 test_common.py 与测试脚本放在同一目录，然后将开发好的NPU 适配版Kernel 代码拷贝到测试脚本中，参照如下命令进行测试：
+ 精度测试：python 测试脚本
+ 性能测试：pytest -v 测试脚本::test_perf --ptfile_path=pt文件

精度测试通过则会输出“pass”，不通过则会输出错误元素占比以及误差最大的元素位置。

性能测试结束后会在当前目录下输出文件夹“result_dir”，文件夹中的“result_dir/localhost.localdomain_XXX_ascend_pt/ASCEND_PROFILER_OUTPUT/op_statistic.csv”文件，就是性能分析结果，其“Avg Time(us)”字段描述Kernel执行的平均时间可用于性能评估。

## 验收规则
1. 提交验收申请：联系昇腾小助手，提交以下交付件进行验收：
+ 开源算子仓fork的个人代码仓链接，需要含设计文档（[请参考设计文档模板](../../../../resources/triton_operator_design_template.md)）、算子工程代码、算子README文档（请参考[README模板](../../../../resources/triton_operator_readme_template.md)）、测试代码；
+ 测试用例文档（根据算子输入输出自行设计，覆盖所有场景，可先提交华为检视）；
+ 测试自验证报告（包括每个算子多个测试场景执行的打屏日志或截图以证明自验证通过，整体测试通过截图，性能数据截图）。
2. PR申请合入：验收通过后在算子开源仓提交PR申请合入。
## 验收标准
+ 精度：
  + float32: 1e-4
  + float16: 1e-3
  + bfloat16: 1e-3
+ 整型、布尔值无精度误差
+ 性能：超出torch API拼接算子性能
+ 参考输入：
  + input.shape=[4, 3, 32, 32], output.shape=[4, 3,  16, 16], input.stride(0)=3072, input.stride(1)=1024, input.stride(2)=32, input.stride(3)=1, input.shape(1)=3, input.shape(2)=32, input.shape(3)=32, output.shape(2)=16, output.shape(3)=16, kernel_h=3, kernel_w=3, stride_h=2, stride_w=2, padding_h=1, padding_w=1, dilation_h=1, dilation_w=1, COUNT_INCLUDE_PAD=True, divisor_override=0, BLOCK_H=8, BLOCK_W=8
  + input.shape=[4, 3, 32, 32], output.shape=[4, 3,  16, 16], input.stride(0)=3072, input.stride(1)=1024, input.stride(2)=32, input.stride(3)=1, input.shape(1)=3, input.shape(2)=32, input.shape(3)=32, output.shape(2)=16, output.shape(3)=16, kernel_h=3, kernel_w=3, stride_h=2, stride_w=2, padding_h=1, padding_w=1, dilation_h=1, dilation_w=1, COUNT_INCLUDE_PAD=False, divisor_override=0, BLOCK_H=8, BLOCK_W=8
  + input.shape=[8, 16, 28, 28], output.shape=[8, 16, 28, 13], input.stride(0)=12544, input.stride(1)=784, input.stride(2)=28, input.stride(3)=1, input.shape(1)=16, input.shape(2)=28, input.shape(3)=28, output.shape(2)=28, output.shape(3)=13, kernel_h=3, kernel_w=5, stride_h=1, stride_w=2, padding_h=1, padding_w=2, dilation_h=1, dilation_w=1, COUNT_INCLUDE_PAD=True, divisor_override=0, BLOCK_H=8, BLOCK_W=8
  + input.shape=[2, 4, 15, 15], output.shape=[2, 4,  8,  8], input.stride(0)=900, input.stride(1)=225, input.stride(2)=15, input.stride(3)=1, input.shape(1)=4, input.shape(2)=15, input.shape(3)=15, output.shape(2)=8, output.shape(3)=8, kernel_h=3, kernel_w=3, stride_h=2, stride_w=2, padding_h=1, padding_w=1, dilation_h=1, dilation_w=1, COUNT_INCLUDE_PAD=True, divisor_override=0, BLOCK_H=8, BLOCK_W=8
  + input.shape=[1, 1, 7, 7], output.shape=[1, 1,  6,  6], input.stride(0)=49, input.stride(1)=49, input.stride(2)=7, input.stride(3)=1, input.shape(1)=1, input.shape(2)=7, input.shape(3)=7, output.shape(2)=6, output.shape(3)=6, kernel_h=2, kernel_w=2, stride_h=1, stride_w=1, padding_h=0, padding_w=0, dilation_h=1, dilation_w=1, COUNT_INCLUDE_PAD=True, divisor_override=1, BLOCK_H=8, BLOCK_W=8
  + input.shape=[1, 64, 56, 56], output.shape=[1, 64, 28, 28], input.stride(0)=200704, input.stride(1)=3136, input.stride(2)=56, input.stride(3)=1, input.shape(1)=64, input.shape(2)=56, input.shape(3)=56, output.shape(2)=28, output.shape(3)=28, kernel_h=3, kernel_w=3, stride_h=2, stride_w=2, padding_h=1, padding_w=1, dilation_h=1, dilation_w=1, COUNT_INCLUDE_PAD=True, divisor_override=0, BLOCK_H=8, BLOCK_W=8
  + input.shape=[2, 8, 16, 16], output.shape=[2, 8,  8,  8], input.stride(0)=2048, input.stride(1)=256, input.stride(2)=16, input.stride(3)=1, input.shape(1)=8, input.shape(2)=16, input.shape(3)=16, output.shape(2)=8, output.shape(3)=8, kernel_h=2, kernel_w=2, stride_h=2, stride_w=2, padding_h=2, padding_w=2, dilation_h=1, dilation_w=1, COUNT_INCLUDE_PAD=False, divisor_override=0, BLOCK_H=8, BLOCK_W=8
  + input.shape=[2, 8, 16, 20], output.shape=[2, 8,  9,  10], input.stride(0)=2560, input.stride(1)=320, input.stride(2)=20, input.stride(3)=1, input.shape(1)=8, input.shape(2)=16, input.shape(3)=20, output.shape(2)=9, output.shape(3)=10, kernel_h=2, kernel_w=2, stride_h=2, stride_w=2, padding_h=1, padding_w=0, dilation_h=1, dilation_w=1, COUNT_INCLUDE_PAD=True, divisor_override=0, BLOCK_H=8, BLOCK_W=8
  + input.shape=[1, 64, 128, 128], output.shape=[1, 64,  64,  64], input.stride(0)= 1048576, input.stride(1)= 16384, input.stride(2)= 128, input.stride(3)=1, input.shape(1)= 64, input.shape(2)=128, input.shape(3)=128, output.shape(2)=64, output.shape(3)=64, kernel_h=3, kernel_w=3, stride_h=2, stride_w=2, padding_h=1, padding_w=1, dilation_h=1, dilation_w=1, COUNT_INCLUDE_PAD=True, divisor_override=0, BLOCK_H=64, BLOCK_W=64
+ 参考数据类型：
  + torch.float16
  + torch.float32
  + torch.bfloat16

**【特别注意】 需实现泛化功能，同时注意测试时的泛化性，验收时会使用泛化数据进行验收**
## 开发环境要求
Atlas A2训练系列产品。
https://hidevlab.huawei.com/online-develop
可选择Notebook或向昇腾小助手申请使用IDE
![online-develop.png](../resources/images/online-develop.png)
CANN版本：开源仓指定CANN版本https://gitcode.com/Ascend/triton-ascend
## 参考内容
+ 文档：[Triton-Ascend环境安装与算子开发文档](https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide.html)
+ 文档：[原生Triton文档](https://triton-lang.org/main/index.html)
+ 样例：[精度测试样例](https://gitcode.com/Ascend/triton-ascend/blob/main/third_party/ascend/unittest/pytest_ut/test_14_accuracy_comparison.py)、[性能测试样例](https://gitcode.com/Ascend/triton-ascend/blob/main/third_party/ascend/unittest/pytest_ut/test_16_profiler.py)
+ 课程：[昇腾线上课程](https://www.hiascend.com/edu/courses?activeTab=%E5%88%9D%E7%BA%A7,%E4%B8%AD%E7%BA%A7,%E9%AB%98%E7%BA%A7) 搜索Triton
