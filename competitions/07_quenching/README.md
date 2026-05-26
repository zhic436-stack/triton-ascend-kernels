# 淬火行动

## 任务介绍

## 目录结构
```
07_quenching/                             # 淬火行动任务目录
└── 2026-Spring                           # 2026年春季任务归档
    ├── JiNan/                            # 济南区域任务归档
    │   └── {community_account}/          # 开发者GitCode用户ID
    │       ├─── file-1                   # 任务相关文件
    │       ├─── ……                       # 任务相关文件
    │       └─── file-n                   # 任务相关文件
    ├── ShangHai/                         # 上海区域任务归档
    │   └── {community_account}/          # 开发者GitCode用户ID
    │       ├─── file-1                   # 任务相关文件
    │       ├─── ……                       # 任务相关文件
    │       └─── file-n                   # 任务相关文件
    └── Other region/                     # 其他区域任务归档
resources                                 # 图片等资源
README.md                                 # 本文档
```
开发者在对应的目录下用 GitCode 用户 ID 新建文件夹，作为任务代码归档。
## 代码提交
### 签署CLA
在参与项目贡献前，请务必仔细阅读项目根目录下的 LICENSE 文件，并确保您的所有贡献符合该许可证的要求。

首次在 Ascend 社区提交 PR 时，开发者需要先签署CLA成为社区贡献者：[CLA使用指南](https://gitcode.com/mywaaagh_admin/infrastructure/blob/master/docs/cla/cla%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97.md)。
未签署 CLA 或者 CLA 签署未通过时 PR 中会有标签“ascend-cla/no”。

![cla-no.png](./resources/images/cla-no.png)

当CLA签署完成时PR中会有标签“ascend-cla/yes”。

![cla-yes.png](./resources/images/cla-yes.png)

注意：提交 PR 的 commit 的邮箱需要与签署 CLA 时填写的邮箱一致。

### 代码提交流程
#### 一、Fork仓库
1. 将 triton-ascend-kernels 仓库 Fork 到您的个人账户
![fork.png](./resources/images/fork.png)
2. 将Fork的仓库克隆到本地环境：
![clone.png](./resources/images/clone.png)
3. 在本地分支进行代码、文档等修改
#### 二、本地开发与验证
1. 参考项目说明文档进行本地开发与构建
2. 确保代码符合贡献要求

#### 三、提交 Pull Request
> 提交要求：PR的标题需要使用“【{年份}{季度}淬火行动{地域}】：任务名称”的形式，如：“【2026春季淬火行动济南】：任务名称1”。
1. 代码验证通过后，提交 PR 到 triton-ascend-kernels 项目，提交时使用的邮箱需要与签署 CLA 时使用的邮箱一致；
```
# 设置邮箱和用户名
git config --global user.email xxx
git config --global user.name yyy
# PR 合入时只允许有一个 commit 多个 commit 可以使用 rebase 进行合并
git rebase -i <本次所有 commit 的中的第一个 commit id>
# 执行 git rebase 后进入交互式修改，如下所示：
# pick a1b2c3d 描述1
# pick e4f5g6h 描述2
# pick i7j8k9l 描述3
# 将被合并的 commit 所属行的 pick 改为 squash 将多个 commit 合并，如下：
# pick a1b2c3d 描述1
# squash e4f5g6h 描述2
# squash i7j8k9l 描述3
# 输入:wq保存并退出，rebase 完成
```
2. 在 PR 的评论区“/compile”触发门禁测试
![compile.png](./resources/images/compile.png)

#### 四、代码审查
1. 测试未通过：根据门禁反馈修改代码

+ codecheck 执行失败
![codecheck.png](./resources/images/codecheck.png)

根据指导建议对代码进行修改
![codecheck2.png](./resources/images/codecheck2.png)
+ pre-commit 执行失败
![pre-commit.png](./resources/images/pre-commit.png)

在本地安装 pre-commit 工具：`pip install pre-commit`，然后执行命令: `pre-commit run --all-files`，执行后本地代码会根据文件[.pre-commit-config.yaml](.pre-commit-config.yaml)的规则被格式化，将格式化的代码提交后重新评论“/compile”触发流水线。

2. 测试通过：PR 将分配给 Committer 进行审查，您可以在PR评论区通过@committer_gitcode_id提醒 Committer 进行审查，然后及时关注审查意见并进行相应调整。
![commiter.png](./resources/images/commiter.png)

3. 可以通过检查选项卡查看流水执行的结果和详细信息。
![check-sheet.png](./resources/images/check-sheet.png)

#### 五、代码合入
PR 审查通过后，代码将合入项目主线。
