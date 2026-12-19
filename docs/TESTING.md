# 运行测试

按[开发指南](DEVELOPMENT.md)准备 Python 3.11 和 Node.js 22 环境。从仓库根目录执行下列命令。常规测试使用合成输入，无需模型密钥或额外题库。

## 后端和浏览器

```bash
python -m ruff check .
python -m pytest -q --cov --cov-config=pyproject.toml --cov-report=term:skip-covered
(cd frontend && npm ci && npx playwright install chromium)
(cd frontend && npm run lint && npm run build && npm run check:sw)
(cd frontend && npm run test:e2e)
```

默认浏览器测试使用模拟 API。部分后端测试需要独立的 PostgreSQL 测试库，未配置时会跳过。[知识库服务](LIGHTRAG.md#验证入口)有独立的依赖和数据库要求。

## 跨重启学习流程

将 `TEST_DATABASE_URL` 指向允许创建和删除 schema 的专用 PostgreSQL 测试库。测试会写入和清理数据，请勿使用业务数据库。

```bash
python scripts/run_learning_flow.py
```

脚本启动本地 Web、FastAPI、临时 Chroma 和 Chromium，替换外部模型调用。浏览器上传带文本层的合成 PDF，完成路径测验并查看批改。API 重启后，测试会核对报告恢复、错题重练、掌握度变化和幂等重放。

## 离线样例

```bash
python scripts/evaluate_learner_memory.py --output artifacts/memory.json
python scripts/evaluate_autonomous.py --output artifacts/autonomous.json
python scripts/evaluate_retrieval.py --output artifacts/retrieval.json
python scripts/benchmark_memory_growth.py --sizes 100 1000 --output artifacts/growth.json
```

- 记忆样例检查文档隔离、偏好和弱点纠正。增长测试检查摘要读取和快照恢复。
- Autonomous 用脚本化模型响应检查工具调用、引用、拒答、故障恢复、追问和重放。故障用例会产生预期的错误日志，验收以退出码和报告中的断言为准。
- 检索默认只运行 BM25。其他方法需要与输入摘要匹配的本地分数文件，可通过 `--scores` 指定。缺少分数时对应结果标为不可用。

[合成样例](../tests/fixtures/)用于验证程序行为。选择真实模型或调用 [A/B 评测接口](EVALUATION.md)会向模型服务发送数据并可能产生费用。提交前请检查待提交文件，把本地报告放入 `artifacts/`，完整数据集和原始日志留在仓库之外。
