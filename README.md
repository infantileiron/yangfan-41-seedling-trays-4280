# 葶芽苗圃·育苗穴盘起苗损耗预估

分苗种交接预计补苗数量和备用池额度不足的穴盘，复核后签发实际补苗。

葶芽苗圃起苗组 · 11 人，每周把土球完整的幼苗移到周转盆。育苗工记录托盘穴深、基质含水、根团紧实度和脱盘保温时长。起苗组原按相同损耗预配补苗，总量看似够而高风险穴盘常短苗。

- 湿度变化对松散根团影响明显，线性外推偏差大。
- 不同播种批不能作为同一份留出。
- 仅按总数备苗无法决定哪种规格先用备用盘。

**上游** 穴盘号、作物、播种批分区、待起苗数、基质湿度、根团紧实度与历史实测损耗。

**下游** 分苗种交接预计补苗数量和备用池额度不足的穴盘，复核后签发实际补苗。

## 业务接口

| 模块 | 接口 |
|---|---|
| 穴盘起苗表 | `GET /api/datasets` 查询，`POST /api/datasets` 按内容哈希登记 CSV |
| 损耗估算任务 | `POST /api/runs` 提交异步计算，`GET /api/runs/{id}` 读取状态、结果和指标 |
| 按盘补苗预测 | `GET /api/domain/transplant-reserves/{run_id}` 提供下游结构化数据，`GET /api/runs/{id}/csv` 导出明细 |
| 按苗种备苗单 | `POST /api/runs/{id}/review` 复核签发，`GET /api/runs/{id}/handoff.csv` 导出已签发项目 |
| 模型版本 | `GET /api/models` 版本与比较记录，`GET /api/models/current` 当前启用版本与指定盲测批，`GET /api/models/evaluations` 盲测批比较记录 |
| 候选换版 | `POST /api/models/candidates` 以新导入的历史数据训练候选，按指定盲测批与现用模型比较并决定是否换版 |
| 审计 | `GET /api/audit` 读取导入、计算、签发、退回记录 |

## 模型与输入

**直方图梯度提升计数均值与保守补苗配额**

以训练穴盘的每苗损耗率为目标，在样本权重使用穴盘苗数，采用 HistGradientBoostingRegressor。留出批比较预测损耗数 MAE 与按总体历史损耗率的基线。以正向残差 80% 经验分位增加风险缓冲；按实际预计缺苗比例排序，从备用池以整株分配，缺额列待补。

| CSV 字段 | 含义 | 格式 |
|---|---|---|
| `sample_id` | 记录编号 | text |
| `split` | 用途 | 训练 / 留出 / 待处理 |
| `batch` | 播种批号 | text |
| `crop` | 苗种 | 鼠尾草 / 矮牵牛 / 百日菊 |
| `plants` | 待起株数 | 8–128 |
| `depth` | 孔穴深度 mm | 10–100 |
| `moisture` | 基质相对湿度 | 0–100 |
| `root` | 根团紧实度 | 0–1 |
| `minutes` | 移出保温时长 min | 0–120 |
| `loss` | 实测损耗株数 | 0–128 · 可空 |

运行参数 `reserve` 默认 24，范围 1–150。按待补比例顺序分配，未覆盖部分送班长补排。

### 模型版本与换版

- 首次启动由种子数据训练**基线模型**并启用；之后不再逐单重训，而是保存模型产物（`/artifacts/model-<id>.joblib`）供复现。
- 提交计算单时把当时启用的模型固定到 `runs.model_id`，排队期间换版不影响这单，worker 只用固定的那版预测。
- `POST /api/models/candidates` 以 `{dataset_id, label, blind_batches}` 训练候选：只用新数据的「训练」行拟合，候选的残差缓冲只在非盲测的「留出」行上校准。盲测批取所有已登记版本中最早的记录，重复导入无法改写被判定的实测值。
- 候选与**当时启用的模型**在指定盲测批上逐批比较预测损耗数的平均绝对误差（MAE）。同一组盲测批只固定一次，后到的候选必须沿用，不能改用别的批。
- 若有任一批候选的 MAE 上升，或两版中有一版的训练/校准见过盲测批，则不换版；各批都不增才换版。评估仍然照常接单。
- 比对与启用在同一把指针行锁下完成，两个候选并发时后一个会跟刚换上的模型重新比较；重试被中断的换版不会重复启用同一候选。
- 版本状态：`active` 现用、`retired` 已退役、`candidate` 待比较、`approved`/`rejected`/`blocked` 为比较结论。

数据不足或输入口径不成立时，任务返回 `failed` 及诊断信息。演示使用固定种子；可用数据版本 SHA-256、运行参数与依赖版本复现。

## 启动

```bash
cp .env.example .env
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19530/healthz
```

API `http://127.0.0.1:19530`，OpenAPI 入口 `/docs`，数据库端口 `18030`（loopback）。
网关、FastAPI、计算 worker、PostgreSQL 16、Redis 均由 Compose 管理。SQLAlchemy 负责持久化，scikit-learn/NumPy 与 SciPy 用于计算。

默认演示账号的邮箱为 `analyst@demo.local`、`reviewer@demo.local` 和 `viewer@demo.local`，统一密码 `Yangfan-demo-2026`。

| 角色 | 权限 |
|---|---|
| 分析员 `analyst` | 导入 CSV、提交计算、读取结果与导出 |
| 复核员 `reviewer` | 检查业务结果、签发或退回复核 |
| 观察员 `viewer` | 读取数据、计算、交接与审计 |

```bash
curl -fsS http://127.0.0.1:19530/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"analyst@demo.local","password":"Yangfan-demo-2026"}'
```

携带返回的 `token`，以 `Authorization: Bearer <token>` 访问业务接口。

## 演示班次

种子数据 `葶芽苗圃_transplant-reserves_2026-11-29.csv` 的文件可从数据版本接口导出。

1. 06:45 交出 葶芽苗圃_transplant-reserves_2026-11-29.csv 与昨日损耗。
2. 06:55 区分播种训练批、盲测批与今晨待起盘。
3. 07:05 输入 24 株备用苗。
4. 07:07 查看留出 MAE 和残差缓冲。
5. 07:15 核对高损耗盘和未覆盖苗数。
6. 07:25 按苗种签发补苗计划。

## 维护

- 在容器内重播 seed，执行 `docker compose exec -T backend python -m scripts.seed_demo`。同内容只登记一次。
- 本地开发可安装 `backend/requirements.txt`，进入 `backend/` 后为 API 与 worker 设置相同的数据库和 Redis 连接，再分别运行 `uvicorn src.main:app` 和 `python -m src.worker`。
- `backend/src/business` 存放数据生成、核心算法和业务交接，`models/routes/services` 管理存储、认证、任务和复核，`scripts/seed_demo.py` 与 `migrations` 负责初始化。
- `BACKEND_PORT`、`DB_PORT` 控制本机端口，`SEED_DEMO` 控制启动演示数据，`DB_PASSWORD` 和 `JWT_SECRET` 配置连接与签名。部署时使用独立签名密钥及数据库密码，并关闭演示数据。
- `Role`、`Stage`、`Decision` 位于 `src/constants/workflow.py`，用于 JWT、运行响应和复核接口。
- 停止本项目用 `docker compose down`，保留数据库与计算产物命名卷。

本项目采用 MIT 许可，详见 LICENSE。
