import pandas as pd
import numpy as np
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve

warnings.filterwarnings('ignore')

# 设置显示选项
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)
pd.set_option('display.width', 1000)

# ==================== 1. 数据加载 ====================
print("=" * 60)
print("1. 数据加载")
print("=" * 60)


def load_data(filepath, sample_frac=0.1):
    """
    加载淘宝用户行为数据
    """
    print(f"正在从 {filepath} 加载数据...")

    # 定义列名
    columns = ['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp']

    # 读取数据（采样减少内存使用）
    try:
        # 先读取前1000行了解数据结构
        df_sample = pd.read_csv(filepath, nrows=1000, names=columns)
        print(f"数据预览（前5行）:\n{df_sample.head()}")

        # 计算总行数（大文件需要分块读取）
        chunk_size = 100000
        total_rows = 0
        for chunk in pd.read_csv(filepath, names=columns, chunksize=chunk_size):
            total_rows += len(chunk)
        print(f"数据集总行数: {total_rows:,}")

        # 采样读取数据
        if total_rows > 1000000:
            # 如果数据太大，使用采样
            print("数据量较大，进行采样...")
            sample_size = int(total_rows * sample_frac)
            skip_rows = lambda i: i > 0 and np.random.rand() > sample_frac
            df = pd.read_csv(filepath, names=columns, skiprows=skip_rows)
        else:
            # 如果数据不大，全部读取
            df = pd.read_csv(filepath, names=columns)

        print(f"实际加载数据行数: {len(df):,}")
        print(f"数据形状: {df.shape}")
        print(f"数据列信息:\n{df.dtypes}")

        return df

    except FileNotFoundError:
        print(f"错误: 文件 {filepath} 未找到!")
        print("请检查文件路径，或手动下载数据集:")
        print("下载地址: https://tianchi.aliyun.com/dataset/649")
        print("将文件保存为: E:\\wenjian\\202330906132 扎巴单争/data/UserBehavior_small.csv\\")
        return None


# 加载数据（请确保文件路径正确）
file_path = "202330906132 扎巴单争/data/UserBehavior_small.csv"
df = load_data(file_path, sample_frac=0.05)  # 使用5%的样本加速处理

if df is None:
    # 如果文件不存在，创建一个示例数据集用于演示
    print("\n创建示例数据集用于演示...")
    np.random.seed(42)
    n_samples = 100000
    df = pd.DataFrame({
        'user_id': np.random.randint(1, 10000, n_samples),
        'item_id': np.random.randint(1, 50000, n_samples),
        'category_id': np.random.randint(1, 1000, n_samples),
        'behavior_type': np.random.choice(['pv', 'buy', 'cart', 'fav'], n_samples, p=[0.8, 0.05, 0.1, 0.05]),
        'timestamp': np.random.randint(1511539200, 1512144000, n_samples)  # 2017-11-25到2017-12-03
    })
    print(f"创建的示例数据形状: {df.shape}")

# ==================== 2. 数据预处理 ====================
print("\n" + "=" * 60)
print("2. 数据预处理")
print("=" * 60)


def preprocess_data(df):
    """数据预处理函数"""
    print("原始数据统计:")
    print(f"行为类型分布:\n{df['behavior_type'].value_counts()}")
    print(f"行为类型比例:\n{df['behavior_type'].value_counts(normalize=True)}")

    # 转换时间戳为日期时间
    print("\n转换时间戳...")
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    df['date'] = df['datetime'].dt.date
    df['hour'] = df['datetime'].dt.hour
    df['weekday'] = df['datetime'].dt.weekday  # 周一=0, 周日=6

    # 创建标签：点击率预测 (pv=1, 其他=0)
    df['is_click'] = (df['behavior_type'] == 'pv').astype(int)

    # 计算用户行为统计特征
    print("计算用户行为统计特征...")
    user_stats = df.groupby('user_id').agg({
        'item_id': 'count',
        'behavior_type': lambda x: (x == 'pv').sum()
    }).rename(columns={'item_id': 'user_total_actions', 'behavior_type': 'user_pv_count'})

    user_stats['user_pv_rate'] = user_stats['user_pv_count'] / user_stats['user_total_actions']

    # 计算商品统计特征
    print("计算商品统计特征...")
    item_stats = df.groupby('item_id').agg({
        'user_id': 'count',
        'behavior_type': lambda x: (x == 'pv').sum()
    }).rename(columns={'user_id': 'item_total_actions', 'behavior_type': 'item_pv_count'})

    item_stats['item_pv_rate'] = item_stats['item_pv_count'] / item_stats['item_total_actions']

    # 计算类别统计特征
    print("计算类别统计特征...")
    category_stats = df.groupby('category_id').agg({
        'item_id': 'count',
        'behavior_type': lambda x: (x == 'pv').sum()
    }).rename(columns={'item_id': 'category_total_actions', 'behavior_type': 'category_pv_count'})

    category_stats['category_pv_rate'] = category_stats['category_pv_count'] / category_stats['category_total_actions']

    # 合并特征
    print("合并特征...")
    df = df.merge(user_stats, on='user_id', how='left')
    df = df.merge(item_stats, on='item_id', how='left')
    df = df.merge(category_stats, on='category_id', how='left')

    # 时间特征
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['weekday_sin'] = np.sin(2 * np.pi * df['weekday'] / 7)
    df['weekday_cos'] = np.cos(2 * np.pi * df['weekday'] / 7)

    # 填充缺失值
    df.fillna(0, inplace=True)

    print(f"预处理后数据形状: {df.shape}")
    print(
        f"特征列: {[col for col in df.columns if col not in ['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp', 'datetime', 'date']]}")

    return df


df = preprocess_data(df)

# ==================== 3. 特征工程 ====================
print("\n" + "=" * 60)
print("3. 特征工程")
print("=" * 60)


def create_features(df):
    """创建模型特征"""
    # 选择特征列
    feature_cols = [
        # 用户特征
        'user_total_actions', 'user_pv_count', 'user_pv_rate',
        # 商品特征
        'item_total_actions', 'item_pv_count', 'item_pv_rate',
        # 类别特征
        'category_total_actions', 'category_pv_count', 'category_pv_rate',
        # 时间特征
        'hour', 'weekday', 'hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos'
    ]

    # 目标列
    target_col = 'is_click'

    X = df[feature_cols]
    y = df[target_col]

    print(f"特征矩阵形状: {X.shape}")
    print(f"目标变量分布:\n{y.value_counts()}")
    print(f"点击率: {y.mean():.4f}")

    return X, y, feature_cols


X, y, feature_cols = create_features(df)

# ==================== 4. 数据集划分 ====================
print("\n" + "=" * 60)
print("4. 数据集划分")
print("=" * 60)

from sklearn.model_selection import train_test_split

# 按时间划分：用前80%时间的数据训练，后20%时间的数据测试
df_sorted = df.sort_values('timestamp')
split_idx = int(len(df_sorted) * 0.8)

X_train_time = df_sorted.iloc[:split_idx][feature_cols]
y_train_time = df_sorted.iloc[:split_idx]['is_click']
X_test_time = df_sorted.iloc[split_idx:][feature_cols]
y_test_time = df_sorted.iloc[split_idx:]['is_click']

print("按时间划分数据集:")
print(f"训练集大小: {len(X_train_time):,}")
print(f"测试集大小: {len(X_test_time):,}")
print(f"训练集点击率: {y_train_time.mean():.4f}")
print(f"测试集点击率: {y_test_time.mean():.4f}")

# 随机划分（对比用）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n随机划分数据集:")
print(f"训练集大小: {len(X_train):,}")
print(f"测试集大小: {len(X_test):,}")
print(f"训练集点击率: {y_train.mean():.4f}")
print(f"测试集点击率: {y_test.mean():.4f}")

# ==================== 5. 模型训练 ====================
print("\n" + "=" * 60)
print("5. 模型训练")
print("=" * 60)


def train_and_evaluate(model, model_name, X_train, X_test, y_train, y_test):
    """训练并评估模型"""
    print(f"\n训练 {model_name}...")
    start_time = time.time()

    # 训练模型
    model.fit(X_train, y_train)
    train_time = time.time() - start_time

    # 预测
    start_time = time.time()
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    predict_time = time.time() - start_time

    # 评估指标
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # 计算AUC（如果有概率预测）
    auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)

    print(f"训练时间: {train_time:.2f}秒")
    print(f"预测时间: {predict_time:.2f}秒")
    print(f"准确率: {accuracy:.4f}")
    print(f"精确率: {precision:.4f}")
    print(f"召回率: {recall:.4f}")
    print(f"F1分数: {f1:.4f}")
    if auc is not None:
        print(f"AUC分数: {auc:.4f}")

    # 计算混淆矩阵的详细指标
    tn, fp, fn, tp = cm.ravel()
    print(f"混淆矩阵 - TN:{tn}, FP:{fp}, FN:{fn}, TP:{tp}")

    return {
        'model': model,
        'name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'train_time': train_time,
        'predict_time': predict_time
    }


# 训练多个模型比较
results = []

# 1. 逻辑回归
lr = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight='balanced',
    solver='lbfgs'
)
lr_result = train_and_evaluate(lr, "逻辑回归", X_train, X_test, y_train, y_test)
results.append(lr_result)

# 2. 随机森林
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)
rf_result = train_and_evaluate(rf, "随机森林", X_train, X_test, y_train, y_test)
results.append(rf_result)

# 3. LightGBM
lgb_model = lgb.LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=7,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1,
    verbosity=-1
)
lgb_result = train_and_evaluate(lgb_model, "LightGBM", X_train, X_test, y_train, y_test)
results.append(lgb_result)

# ==================== 6. 模型评估与可视化 ====================
print("\n" + "=" * 60)
print("6. 模型评估与可视化")
print("=" * 60)


# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def create_visualizations(results, X_test, y_test):
    """创建可视化图表"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('淘宝用户点击率预测模型评估', fontsize=16)

    # 1. 模型性能对比条形图
    ax1 = axes[0, 0]
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    metric_names = ['准确率', '精确率', '召回率', 'F1']

    x = np.arange(len(results))
    width = 0.2

    for i, metric in enumerate(metrics):
        values = [r[metric] for r in results]
        ax1.bar(x + i * width - width * 1.5, values, width, label=metric_names[i])

    ax1.set_xlabel('模型')
    ax1.set_ylabel('分数')
    ax1.set_title('模型性能对比')
    ax1.set_xticks(x)
    ax1.set_xticklabels([r['name'] for r in results])
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. ROC曲线
    ax2 = axes[0, 1]
    for result in results:
        if result['y_pred_proba'] is not None:
            fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
            auc = result['auc']
            ax2.plot(fpr, tpr, label=f"{result['name']} (AUC={auc:.3f})")

    ax2.plot([0, 1], [0, 1], 'k--', label='随机猜测')
    ax2.set_xlabel('假正率')
    ax2.set_ylabel('真正率')
    ax2.set_title('ROC曲线')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. 精确率-召回率曲线
    ax3 = axes[0, 2]
    for result in results:
        if result['y_pred_proba'] is not None:
            precision_vals, recall_vals, _ = precision_recall_curve(y_test, result['y_pred_proba'])
            ax3.plot(recall_vals, precision_vals, label=result['name'])

    ax3.set_xlabel('召回率')
    ax3.set_ylabel('精确率')
    ax3.set_title('精确率-召回率曲线')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. 特征重要性（LightGBM）
    ax4 = axes[1, 0]
    if 'LightGBM' in [r['name'] for r in results]:
        lgb_idx = [r['name'] for r in results].index('LightGBM')
        lgb_model = results[lgb_idx]['model']

        # 获取特征重要性
        importances = lgb_model.feature_importances_
        indices = np.argsort(importances)[::-1]

        # 取前15个最重要的特征
        top_n = min(15, len(feature_cols))
        top_features = [feature_cols[i] for i in indices[:top_n]]
        top_importances = importances[indices[:top_n]]

        ax4.barh(range(top_n), top_importances[::-1])
        ax4.set_yticks(range(top_n))
        ax4.set_yticklabels(top_features[::-1])
        ax4.set_xlabel('重要性')
        ax4.set_title('LightGBM特征重要性（前15）')

    # 5. 混淆矩阵热力图（LightGBM）
    ax5 = axes[1, 1]
    if 'LightGBM' in [r['name'] for r in results]:
        lgb_idx = [r['name'] for r in results].index('LightGBM')
        y_pred = results[lgb_idx]['y_pred']

        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax5)
        ax5.set_xlabel('预测标签')
        ax5.set_ylabel('真实标签')
        ax5.set_title('LightGBM混淆矩阵')

    # 6. 训练/预测时间对比
    ax6 = axes[1, 2]
    models = [r['name'] for r in results]
    train_times = [r['train_time'] for r in results]
    predict_times = [r['predict_time'] for r in results]

    x = np.arange(len(models))
    width = 0.35

    ax6.bar(x - width / 2, train_times, width, label='训练时间', color='skyblue')
    ax6.bar(x + width / 2, predict_times, width, label='预测时间', color='lightcoral')

    ax6.set_xlabel('模型')
    ax6.set_ylabel('时间（秒）')
    ax6.set_title('训练与预测时间对比')
    ax6.set_xticks(x)
    ax6.set_xticklabels(models)
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('淘宝用户点击率预测模型评估.png', dpi=300, bbox_inches='tight')
    plt.show()


# 创建可视化
create_visualizations(results, X_test, y_test)

# ==================== 7. 不同参数对比 ====================
print("\n" + "=" * 60)
print("7. 不同参数对比分析")
print("=" * 60)


def parameter_analysis():
    """参数敏感性分析"""
    print("LightGBM参数敏感性分析:")

    # 测试不同的学习率
    learning_rates = [0.01, 0.05, 0.1, 0.2]
    lr_results = []

    for lr in learning_rates:
        model = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=lr,
            max_depth=7,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1,
            verbosity=-1
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        f1 = f1_score(y_test, y_pred)
        lr_results.append(f1)
        print(f"学习率 {lr}: F1分数 = {f1:.4f}")

    # 测试不同的树数量
    n_estimators_list = [50, 100, 200, 300]
    ne_results = []

    for n_est in n_estimators_list:
        model = lgb.LGBMClassifier(
            n_estimators=n_est,
            learning_rate=0.1,
            max_depth=7,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1,
            verbosity=-1
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        f1 = f1_score(y_test, y_pred)
        ne_results.append(f1)
        print(f"树数量 {n_est}: F1分数 = {f1:.4f}")

    # 可视化参数分析
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(learning_rates, lr_results, marker='o')
    axes[0].set_xlabel('学习率')
    axes[0].set_ylabel('F1分数')
    axes[0].set_title('学习率对模型性能的影响')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(n_estimators_list, ne_results, marker='o', color='orange')
    axes[1].set_xlabel('树的数量')
    axes[1].set_ylabel('F1分数')
    axes[1].set_title('树数量对模型性能的影响')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('参数敏感性分析.png', dpi=300, bbox_inches='tight')
    plt.show()


# 执行参数分析
parameter_analysis()

# ==================== 8. 预测与应用 ====================
print("\n" + "=" * 60)
print("8. 预测与应用")
print("=" * 60)

# 使用最佳模型进行预测
best_result = max(results, key=lambda x: x['f1'])
print(f"最佳模型: {best_result['name']} (F1分数: {best_result['f1']:.4f})")

# 对新数据进行预测（示例）
print("\n示例预测:")
sample_data = X_test.iloc[:5].copy()
predictions = best_result['model'].predict(sample_data)
pred_probas = best_result['model'].predict_proba(sample_data)[:, 1] if hasattr(best_result['model'],
                                                                               "predict_proba") else None

print("样本特征:")
print(sample_data)
print(f"\n预测结果 (是否点击): {predictions}")
if pred_probas is not None:
    print(f"点击概率: {pred_probas}")

# 保存模型
import joblib

joblib.dump(best_result['model'], 'best_ctr_model.pkl')
print(f"\n最佳模型已保存为 'best_ctr_model.pkl'")

# ==================== 9. 模型优化建议 ====================
print("\n" + "=" * 60)
print("9. 模型优化建议")
print("=" * 60)

print("基于以上分析，提出以下优化建议:")
print("\n1. 特征工程优化:")
print("   - 添加用户序列特征：用户最近N次行为序列")
print("   - 添加商品协同特征：相似商品的点击率")
print("   - 添加时间衰减特征：最近行为权重更高")
print("   - 添加交叉特征：用户×商品，用户×类目")

print("\n2. 模型优化:")
print("   - 使用深度学习模型：Wide&Deep, DeepFM")
print("   - 集成学习：Stacking多个模型")
print("   - 超参数调优：使用Optuna或GridSearchCV")

print("\n3. 数据层面优化:")
print("   - 处理数据不平衡：使用SMOTE或调整类别权重")
print("   - 时间序列验证：严格按时间划分验证集")
print("   - 增加负采样策略：针对购买预测任务")

print("\n4. 业务应用展望:")
print("   - 个性化推荐：基于点击预测推荐商品")
print("   - 广告投放：识别高点击率用户群体")
print("   - 用户留存：预测用户流失风险")
print("   - 库存管理：预测商品需求趋势")

# ==================== 10. 总结 ====================
print("\n" + "=" * 60)
print("总结")
print("=" * 60)

# 模型对比总结
print("\n模型性能总结:")
print("-" * 80)
print(f"{'模型':<15} {'准确率':<10} {'精确率':<10} {'召回率':<10} {'F1分数':<10} {'AUC':<10}")
print("-" * 80)
for result in results:
    print(
        f"{result['name']:<15} {result['accuracy']:<10.4f} {result['precision']:<10.4f} {result['recall']:<10.4f} {result['f1']:<10.4f} {result['auc'] if result['auc'] else 'N/A':<10}")
print("-" * 80)

# 最佳实践建议
print("\n最佳实践建议:")
print("1. 对于点击率预测任务，LightGBM通常表现最佳")
print("2. 特征工程比模型选择更重要，应重点关注特征设计")
print("3. 严格按时间划分数据集以避免数据泄露")
print("4. 处理类别不平衡问题可以显著提升少数类的预测性能")

print("\n" + "=" * 60)
print("分析结束!")
print("=" * 60)