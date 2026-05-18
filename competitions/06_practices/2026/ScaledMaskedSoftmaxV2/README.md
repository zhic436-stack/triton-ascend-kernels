# ScaledMaskedSoftmaxV2
## 功能说明
+ 算子功能：将输入的数据x先进行scale缩放和mask，然后执行softmax的输出。
+ 计算公式：y=Softmax((scale∗x)∗mask,dim=−1)
## 参数说明
| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 公式中的输入x。 | FLOAT | ND |
| mask | 输入 | 公式中的输入mask。 | BOOL | ND |
| scale | 属性 | 公式中的scale。 | DOUBLE | - |
| y | 输出 | 公式中的y。 | FLOAT | ND |
## 约束说明
+ 输入 x 和 mask 必须是4维
