import pandas as pd
import numpy as np
import math
import itertools
import re
from scipy.special import expit  # Sigmoid函数

# ==========================================
# 🔧 实验配置区域 (Configuration)
# ==========================================
# 输入输出文件路径
FILE_PATH = r"C:\Users\u2024\Downloads\2026_MCM_Problem_C_Data (1).csv"
OUTPUT_FILE = 'DWTS_Final_Research_Results.csv'

# 全局随机种子 (保证实验可复现性 - Critical for Research)
RANDOM_SEED = 42

# 模拟参数
# SIM_COUNT_HIGH: 用于 Phase 2/3 的蒙特卡洛模拟次数
# 建议: 调试用 10000, 最终论文生成用 100000
SIM_COUNT_LOW = 10000
SIM_COUNT_HIGH = 50000

# 模型超参数 (基于理论假设)
ALPHA_PARAM = 0.8  # Phase 2: Dirichlet分布参数 (<1 模拟马太效应/头部明星)
SIGMOID_K = 0.3  # Phase 3: 评委有限理性系数 (Bounded Rationality)

# 初始化随机种子
np.random.seed(RANDOM_SEED)


# ==========================================
# 1. 核心推断算法库 (Inference Engines)
# ==========================================

def predict_phase1_ranking(judge_scores, eliminated_name, contestant_names):
    """
    [Phase 1: S1-S2] 排名法 + 分级打破平局 (Hierarchical Tie-Breaking)
    ---------------------------------------------------------
    Metric Definition:
    - Prediction: Expected Fan Rank (Lower is better)
    - Certainty: Ratio of feasible permutations to total searched space.
    """
    n = len(contestant_names)
    # 评委排名: 分数越高(大)，Rank数值越小(1)。method='min'处理并列
    judge_ranks = pd.Series(judge_scores).rank(ascending=False, method='min').values

    valid_fan_ranks = []

    # 策略选择: 小样本全排列(Exact)，大样本随机采样(Approx)
    # 阈值设为 9 (9! = 362,880, 计算可接受)
    if n <= 9:
        iterator = itertools.permutations(range(1, n + 1))
        denominator = math.factorial(n)
    else:
        # 保证可复现的随机采样
        iterator = (np.random.permutation(np.arange(1, n + 1)) for _ in range(SIM_COUNT_HIGH))
        denominator = SIM_COUNT_HIGH

    for fan_perm in iterator:
        fan_ranks = np.array(fan_perm)
        total_ranks = judge_ranks + fan_ranks

        # 判定淘汰: 总排名数值最大者
        max_rank = np.max(total_ranks)
        candidates_idx = [i for i, x in enumerate(total_ranks) if x == max_rank]

        final_loser_idx = -1

        # === 平局处理逻辑 (Tie-Breaking Mechanism) ===
        if len(candidates_idx) == 1:
            final_loser_idx = candidates_idx[0]
        else:
            # 规则A: 比较评委分 (分低者淘汰 - 评委权威性假设)
            tied_scores = [judge_scores[i] for i in candidates_idx]
            min_score = min(tied_scores)
            score_candidates = [i for i, s in zip(candidates_idx, tied_scores) if s == min_score]

            if len(score_candidates) == 1:
                final_loser_idx = score_candidates[0]
            else:
                # 规则B: 比较粉丝排名 (粉丝票少者淘汰 - 民意假设)
                # 注意: fan_rank 数值大代表排名靠后(票少)
                tied_fan = [fan_ranks[i] for i in score_candidates]
                max_fan = max(tied_fan)
                # 若极罕见再次平局，取第一个 (Python sort stability)
                final_loser_idx = [i for i, r in zip(score_candidates, tied_fan) if r == max_fan][0]

        # 验证: 模拟结果是否匹配历史真实淘汰
        if contestant_names[final_loser_idx] == eliminated_name:
            valid_fan_ranks.append(fan_ranks)

    # 汇总结果
    if not valid_fan_ranks:
        return None, 0.0

    avg_ranks = np.mean(valid_fan_ranks, axis=0)
    certainty = len(valid_fan_ranks) / denominator
    return dict(zip(contestant_names, avg_ranks)), certainty


def predict_phase2_percentage(judge_scores, eliminated_name, contestant_names):
    """
    [Phase 2: S3-S27] 百分比法 + Dirichlet分布
    ---------------------------------------------------------
    Metric Definition:
    - Prediction: Expected Fan Vote Share (0.0 - 1.0)
    - Certainty: Conditional Acceptance Probability (P(Data|Model)).
    """
    n = len(contestant_names)
    total_j = sum(judge_scores)
    if total_j == 0: total_j = 1  # 防止除零
    judge_pct = np.array([s / total_j for s in judge_scores])

    valid_samples = []

    for _ in range(SIM_COUNT_LOW):
        # 核心假设: 粉丝投票服从 Dirichlet 分布
        # Alpha < 1 模拟头部效应 (Rich-get-richer)
        fan_pct = np.random.dirichlet([ALPHA_PARAM] * n)

        # 规则: 50/50 权重求和
        total_score = judge_pct + fan_pct

        # 判定淘汰: 总分最小者
        min_idx = np.argmin(total_score)

        if contestant_names[min_idx] == eliminated_name:
            valid_samples.append(fan_pct)

    if not valid_samples:
        return None, 0.0

    avg_pct = np.mean(valid_samples, axis=0)
    certainty = len(valid_samples) / SIM_COUNT_LOW
    return dict(zip(contestant_names, avg_pct)), certainty


def predict_phase3_bottom2(judge_scores, eliminated_name, contestant_names):
    """
    [Phase 3: S28-S34] 排名法 + 评委拯救 (Bottom 2 Save)
    ---------------------------------------------------------
    Metric Definition:
    - Prediction: Expected Fan Rank (Weighted)
    - Certainty: Weighted Feasibility Likelihood (Sum of weights / N).
    """
    n = len(contestant_names)
    judge_ranks = pd.Series(judge_scores).rank(ascending=False, method='min').values

    valid_samples = []
    weights = []

    for _ in range(SIM_COUNT_LOW):
        fan_ranks = np.random.permutation(np.arange(1, n + 1))
        total_ranks = judge_ranks + fan_ranks

        # 找出总排名最差的两人 (Bottom 2)
        # argsort从小到大排，取最后两个索引
        bottom2_idx = np.argsort(total_ranks)[-2:]
        bottom2_names = [contestant_names[i] for i in bottom2_idx]

        # 验证: 真实淘汰者是否进入了 Bottom 2
        if eliminated_name in bottom2_names:
            # === 评委行为建模 (Judge Behavior Modeling) ===
            # 识别幸存者 (Survivor) 和淘汰者 (Eliminated)
            survivor_name = [x for x in bottom2_names if x != eliminated_name][0]
            s_idx = contestant_names.index(survivor_name)
            e_idx = contestant_names.index(eliminated_name)

            # 计算评委分差 (Score Diff)
            # 假设: 幸存者分越高，评委保他的概率越大 (Rationality)
            diff = judge_scores[s_idx] - judge_scores[e_idx]

            # 使用 Sigmoid 函数将分差转化为概率 (Softmax variant)
            prob = expit(SIGMOID_K * diff)

            valid_samples.append(fan_ranks)
            weights.append(prob)

    if not valid_samples:
        return None, 0.0

    # 防止权重和为0
    if np.sum(weights) == 0:
        return None, 0.0

    # 加权平均
    avg_ranks = np.average(valid_samples, axis=0, weights=weights)
    certainty = np.sum(weights) / SIM_COUNT_LOW
    return dict(zip(contestant_names, avg_ranks)), certainty


# ==========================================
# 2. 数据处理管道 (Data Processing Pipeline)
# ==========================================

def get_max_weeks_for_season(df_season):
    """动态识别该季度的最大周数"""
    max_w = 0
    for col in df_season.columns:
        # 正则匹配 week{N}_judge...
        match = re.match(r'week(\d+)_judge', col)
        if match:
            w = int(match.group(1))
            if w > max_w:
                max_w = w
    return max_w


def process_all_seasons():
    print(f"Loading data from: {FILE_PATH}...")
    try:
        df = pd.read_csv(FILE_PATH)
        # 标准化列名: 小写, 去除首尾空格
        df.columns = [c.strip().lower() for c in df.columns]
    except FileNotFoundError:
        print(f"Error: File {FILE_PATH} not found.")
        return

    all_results = []

    # 遍历 S1 - S34
    for season in range(1, 35):
        df_season = df[df['season'] == season].copy()
        if df_season.empty:
            continue

        print(f"Processing Season {season}...")

        # 动态获取该季最大周数
        max_weeks = get_max_weeks_for_season(df_season)

        for week in range(1, max_weeks + 1):
            # === 数据提取 (Data Extraction) ===
            week_col_prefix = f'week{week}_judge'
            active_contestants = []
            active_scores = []
            eliminated_this_week = None

            for idx, row in df_season.iterrows():
                # 计算该选手本周评委总分
                score_sum = 0
                count = 0
                for j in range(1, 5):  # Check judge 1-4
                    col = f'{week_col_prefix}{j}_score'
                    if col in df.columns:
                        try:
                            val = float(row[col])
                            if not pd.isna(val) and val > 0:
                                score_sum += val
                                count += 1
                        except:
                            pass

                # 有评委分才视为在场 (Active)
                if count > 0:
                    active_contestants.append(row['celebrity_name'])
                    active_scores.append(score_sum)

                # 检查是否本周淘汰
                res_str = str(row['results']).lower()
                if f"eliminated week {week}" in res_str:
                    eliminated_this_week = row['celebrity_name']

            # 边界条件检查
            if not eliminated_this_week:
                continue  # 本周无人淘汰 (如退赛、非淘汰周)

            if eliminated_this_week not in active_contestants:
                # 可能是数据录入错误，或者该周是双淘汰的第二人但没分，跳过防止报错
                continue

            # === 模型选择 (Model Selection) ===
            prediction = None
            certainty = 0.0
            method_name = ""

            try:
                if 1 <= season <= 2:
                    method_name = "Phase 1: Ranking (Exact)"
                    prediction, certainty = predict_phase1_ranking(active_scores, eliminated_this_week,
                                                                   active_contestants)
                elif 3 <= season <= 27:
                    method_name = "Phase 2: Percentage (Dirichlet)"
                    prediction, certainty = predict_phase2_percentage(active_scores, eliminated_this_week,
                                                                      active_contestants)
                elif 28 <= season <= 34:
                    method_name = "Phase 3: Ranking (Judge Save)"
                    prediction, certainty = predict_phase3_bottom2(active_scores, eliminated_this_week,
                                                                   active_contestants)
            except Exception as e:
                print(f"  [Warning] S{season} W{week}: Calculation failed - {e}")
                continue

            # === 结果记录 (Result Logging) ===
            if prediction:
                for name, val in prediction.items():
                    res_row = {
                        'Season': season,
                        'Week': week,
                        'Contestant': name,
                        'Judge_Score_Sum': active_scores[active_contestants.index(name)],
                        'Actual_Result': 'Eliminated' if name == eliminated_this_week else 'Safe',
                        'Prediction_Method': method_name,
                        'Model_Certainty': certainty
                    }

                    # 根据方法不同，填充不同列
                    if "Percentage" in method_name:
                        res_row['Predicted_Fan_Vote_Share'] = val
                        res_row['Predicted_Fan_Rank'] = None
                    else:
                        res_row['Predicted_Fan_Vote_Share'] = None
                        res_row['Predicted_Fan_Rank'] = val

                    all_results.append(res_row)
            else:
                # 记录无法解释的情况 (用于论文中的 Error Analysis)
                pass

    # === 文件导出 (Export) ===
    if all_results:
        res_df = pd.DataFrame(all_results)
        # 调整列顺序
        cols = ['Season', 'Week', 'Contestant', 'Judge_Score_Sum',
                'Predicted_Fan_Vote_Share', 'Predicted_Fan_Rank',
                'Actual_Result', 'Model_Certainty', 'Prediction_Method']

        # 确保所有列存在
        for c in cols:
            if c not in res_df.columns: res_df[c] = None

        res_df = res_df[cols]
        res_df.to_csv(OUTPUT_FILE, index=False)
        print(f"\n[Success] Process completed.")
        print(f"Results saved to: {OUTPUT_FILE}")
        print(f"Total predictions generated: {len(res_df)}")
    else:
        print("[Error] No predictions generated. Check your data file.")


if __name__ == '__main__':
    process_all_seasons()