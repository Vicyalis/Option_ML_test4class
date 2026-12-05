# 期权隐含波动率曲面的神经网络建模与自动微分求 Greeks

[![English](https://img.shields.io/badge/lang-English-2f6fbb?style=flat-square)](README.md)
[![简体中文](https://img.shields.io/badge/lang-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-b8b8b8?style=flat-square)](README.zh-CN.md)

机器学习课程作业。

## 做了什么

用上证 50ETF 等五个期权标的 2015 至 2026 年的全部日频数据，训练神经网络学习隐含波动率曲面，再用自动微分从曲面求导，得到传统 Black-Scholes 公式里没有的修正项。

核心结论：神经网络在拟合精度上只比三次多项式好 7%（0.0639 对 0.0686），但它可以被求二阶导。用全微分算出的 Delta 与教科书 Delta 平均相差 21.6%，这一项在传统理论里恒等于零，因为传统理论假设波动率是常数。

完整推导、代码和结果见报告，中英文各一份：

- 中文：report/option_iv_surface_report_CN.pdf
- English: report/option_iv_surface_report_EN.pdf

## 目录

~~~text
option-ml-submit/
├── report/
│   ├── option_iv_surface_report_CN.pdf   中文版：推导 + 代码 + 结果
│   └── option_iv_surface_report_EN.pdf   English version
├── code/                              25 个脚本，按执行顺序编号
├── results/
│   ├── figures/                       五张结果图
│   └── logs/                          全部数值结果的原始 JSON/CSV
├── data/
│   ├── sample_panel.csv               5,195 行样本（完整数据 87 万行）
│   └── SCHEMA.md                      字段说明与清洗规则
└── README.md
~~~

## 环境

~~~text
numpy==2.5.4
pandas==3.1.1
scipy==1.18.1
matplotlib==3.11.2
scikit-learn==1.9.1
torch==2.15.0
lightgbm==4.7.0
~~~

## 怎么跑

完整流程需要联网抓取上交所数据，约 4 分钟。

~~~bash
python code/fetch_history.py        # 抓取 2015-02-09 起全部期权风险指标
python code/build_panel_full.py     # 合并 IV、Greeks、标的价格，生成面板
python code/p0_lock.py              # 冻结数据哈希与切分点
python code/p1b_baselines.py        # 五个基线模型
python code/p2b_tune.py             # 神经网络调参
python code/p3_svi.py               # SVI 参数化曲面
python code/p6_greeks.py            # 希腊字母三方对比
python code/p7_classify.py          # 明日 IV 方向分类
python code/p8_test.py              # 测试集（只运行一次）
python code/p9_figures.py           # 出五张图
~~~

只用样本数据验证时，需要把 p1b_baselines.py 里加载数据的路径指向 data/sample_panel.csv。样本量太小，结果与报告里的数字不会一致，只用来确认代码能跑通。

## 主要结果

### 验证集模型对比（77,430 行）

| 模型 | 均方根误差 | R² |
|---|---|---|
| 神经网络 | 0.06386 | 0.826 |
| 三次多项式 | 0.06861 | 0.791 |
| LightGBM | 0.07099 | 0.777 |
| 线性回归 | 0.09054 | 0.636 |
| SVR (RBF) | 0.09406 | 0.608 |
| 常数基线 | 0.16002 | −0.136 |

误差单位是波动率点。神经网络与三次多项式之差 −0.00475，自助法 95% 区间 [−0.00513, −0.00438]，一千次重采样没有一次反转。

### 消融

| 配置 | 均方根误差 | 相对变化 |
|---|---|---|
| 完整模型 | 0.06386 | — |
| 去掉水平变量 | 0.11311 | +77% |
| 去掉标的 embedding | 0.06638 | +3.9% |
| 线性目标 | 0.06638 | +3.9% |
| 对数目标 | 0.07454 | +16.7% |
| vega 加权损失 | 0.07669 | +20.1% |

### 自带实现与交易所官方值对比

把上交所公布的隐含波动率代入自己写的 Black-Scholes，算出的 Greeks 与官方公布值对比：

| 希腊字母 | 相关系数 | 均方根误差 |
|---|---|---|
| Delta | 0.9999 | 0.0090 |
| Gamma | 0.9997 | 0.0217 |
| Vega | 0.9995 | 0.0125 |
| Theta | 0.9960 | 0.0219 |

### 测试集（协议冻结阶段解封一次）

| 模型 | 均方根误差 | R² |
|---|---|---|
| 三次多项式 | 0.0820 | 0.724 |
| LightGBM | 0.0850 | 0.703 |
| 神经网络 | 0.0871 | 0.689 |
| 常数基线 | 0.1870 | — |

测试集成绩来自优化前的模型。之后的调参全部只在验证集上做，没有第二次解封，所以最终模型没有测试集分数。这是有意为之：再看一次测试集，之前那张表上的数字就都成了被选择过的。

## 代码说明

| 文件 | 作用 |
|---|---|
| sse_data.py | 上交所接口封装，合约代码解析，交易日历 |
| fetch_history.py | 十四线程并发抓取，按年存 CSV，可断点续传 |
| build_panel_full.py | 合并 IV、Greeks、标的收盘价，算 k 与 tau |
| splits.py | 清洗与时间切分的唯一来源 |
| common.py | 路径常量、数据加载、特征函数、评价函数 |
| bs.py | Black-Scholes 定价、解析 Greeks、Brent 反解 |
| p0_lock.py | 冻结数据哈希与切分点，写 logs/split.json |
| p1b_baselines.py | 常数、线性、三次多项式、SVR、LightGBM |
| p2_mlp.py 与 p2b_tune.py | 网络定义、训练、超参搜索 |
| p3_svi.py | 每个到期日单独拟合 SVI 五参数 |
| p6_greeks.py | 解析 Greeks、模型 Greeks、官方 Greeks 三方对比 |
| p7_classify.py | 明日 IV 涨跌方向二分类 |
| p8_test.py | 测试集评估，只运行一次 |
| p9_figures.py | 生成五张结果图 |
| p10_audit.py | 泄漏审计、切片误差 |
| p11 至 p18 | 优化循环：消融、验证、自助法、筛选、网格、正则、终选、对比 |
| build_pdf.py | Markdown 转 PDF，供生成报告用 |

## 数据来源

上海证券交易所《期权风险指标》每日接口。

~~~text
GET http://query.sse.com.cn/commonQuery.do
    ?isPagination=false&trade_date=YYYYMMDD
    &sqlId=SSE_ZQPZ_YSP_GGQQZSXT_YSHQ_QQFXZB_DATE_L&contractSymbol=
Referer: http://www.sse.com.cn/
~~~

返回每个合约的官方隐含波动率与五个希腊字母。用官方值而不是自己反解，是为了保留一份外部参照：如果全流程都由自己计算，实现里错了也没有东西能对照。

覆盖 2015 年 2 月 9 日（上证 50ETF 期权上市首日）至 2026 年 12 月 2 日，2,870 个交易日。

## 已知问题

高波动率区域系统性低估。IV 大于 0.36 的区间，均方根误差 0.104，平均偏差 −0.072，少报七个波动率点。这是回归到均值的后果，对数目标、vega 加权、比值目标三个方案都只缓解没有根治。

科创 50 两个标的误差是 50ETF 的四倍，原因在样本量（6 千行对 20 万行），不在模型。

利率与分红取常数 r=0.018、q=0，导致 Delta 有 −0.0068 的系统偏差。
