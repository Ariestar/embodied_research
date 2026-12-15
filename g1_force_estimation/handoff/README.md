# G1 手部三维力估计交接包

交接书第 2 页可直接分配 F0。第 7 页说明本包样例。Word 供填入负责人、日期和复核记录，PDF 供分发。

## 只用 Python 和 NumPy 复核

解压后在本目录执行以下两条命令。

```bash
python examples/check_projection.py
python examples/check_inputs.py
```

第一个示例应输出合力分量 [2, -3, 6] 和约 7 N 的模长。第二个检查两条右臂记录，分别输出运行 ID 和侧别。两个示例均直接取自交接书，无需联网或安装 MuJoCo。它们只检验算例与输入格式，完整的 F0 接口和异常测试仍由接手团队开发。

## 样例使用范围

- 估计器只读取 inputs，逐步使用 proprio.npz，按需从 model.json 取固定配置。运行标识只作索引，不能作为模型特征。
- 测试人员在预测落盘后使用 evaluation。这里保存原始 metadata.json、truth.jsonl 及配对摘要。不要把这些文件传给估计器或用于训练、阈值标定。
- 两条样例由 MuJoCo 3.3.7、NumPy 2.2.6 和 Python 3.11.17 复跑主项目 P1.1b 生成。软件版本和源码校验值见 model.json。仅供接口联调，不计入精度验收，也不表明 P1.1b 已完成正式审核。
- 交接包不含机器人网格、完整项目源码或模型权重。需要重新采集时，请按主仓库 README.md 准备环境与模型。
- SHA256SUMS 包含其余文件的校验值。在解压目录执行 sha256sum -c SHA256SUMS 可校验完整性。
