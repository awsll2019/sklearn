import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
import math
import random
from collections import Counter

warnings.filterwarnings('ignore')

# 设置显示选项
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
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
    由于原始数据约1亿条，这里采样进行分析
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
            # 使用系统采样方法
            skip_rows = lambda i: i > 0 and random.random() > sample_frac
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
        print("将文件保存为: E:\\wenjian\\202330906132 扎巴单争/data/UserBehavior_small.csv")
        return None


# 加载数据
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
    # 手动实现groupby功能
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

    X = df[feature_cols].values
    y = df[target_col].values

    print(f"特征矩阵形状: {X.shape}")
    unique, counts = np.unique(y, return_counts=True)
    print(f"目标变量分布: 0={counts[0]}, 1={counts[1] if len(counts) > 1 else 0}")
    print(f"点击率: {y.mean():.4f}")

    return X, y, feature_cols


X, y, feature_cols = create_features(df)

# ==================== 4. 数据集划分 ====================
print("\n" + "=" * 60)
print("4. 数据集划分")
print("=" * 60)


def train_test_split(X, y, test_size=0.2, random_state=42):
    """自主实现训练集测试集划分"""
    np.random.seed(random_state)
    n_samples = len(y)
    n_test = int(n_samples * test_size)

    # 生成随机索引
    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    print(f"训练集大小: {len(X_train):,}")
    print(f"测试集大小: {len(X_test):,}")
    print(f"训练集点击率: {y_train.mean():.4f}")
    print(f"测试集点击率: {y_test.mean():.4f}")

    return X_train, X_test, y_train, y_test


# 随机划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ==================== 5. 自主实现评估指标 ====================
print("\n" + "=" * 60)
print("5. 自主实现评估指标")
print("=" * 60)


class Metrics:
    """自主实现的评估指标计算器"""

    @staticmethod
    def accuracy(y_true, y_pred):
        """准确率"""
        correct = np.sum(y_true == y_pred)
        total = len(y_true)
        return correct / total if total > 0 else 0.0

    @staticmethod
    def precision(y_true, y_pred):
        """精确率"""
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0

    @staticmethod
    def recall(y_true, y_pred):
        """召回率"""
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0

    @staticmethod
    def f1_score(y_true, y_pred):
        """F1分数"""
        precision = Metrics.precision(y_true, y_pred)
        recall = Metrics.recall(y_true, y_pred)
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)

    @staticmethod
    def confusion_matrix(y_true, y_pred):
        """混淆矩阵"""
        # 获取所有类别
        classes = np.unique(np.concatenate([y_true, y_pred]))
        n_classes = len(classes)

        # 创建混淆矩阵
        cm = np.zeros((n_classes, n_classes), dtype=int)

        # 填充矩阵
        for i in range(len(y_true)):
            true_idx = np.where(classes == y_true[i])[0][0]
            pred_idx = np.where(classes == y_pred[i])[0][0]
            cm[true_idx][pred_idx] += 1

        return cm, classes

    @staticmethod
    def roc_auc(y_true, y_pred_proba):
        """ROC曲线和AUC计算"""
        # 获取所有可能的阈值
        thresholds = np.sort(np.unique(y_pred_proba))
        thresholds = np.append(thresholds, 1.1)  # 添加一个大于1的阈值

        tpr_list = []  # 真正例率
        fpr_list = []  # 假正例率

        # 计算每个阈值下的TPR和FPR
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)

            tp = np.sum((y_true == 1) & (y_pred == 1))
            fp = np.sum((y_true == 0) & (y_pred == 1))
            tn = np.sum((y_true == 0) & (y_pred == 0))
            fn = np.sum((y_true == 1) & (y_pred == 0))

            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

            tpr_list.append(tpr)
            fpr_list.append(fpr)

        # 计算AUC（梯形法）
        auc = 0.0
        for i in range(1, len(fpr_list)):
            auc += (fpr_list[i] - fpr_list[i - 1]) * (tpr_list[i] + tpr_list[i - 1]) / 2

        return auc, fpr_list, tpr_list, thresholds


# ==================== 6. 自主实现逻辑回归 ====================
print("\n" + "=" * 60)
print("6. 自主实现逻辑回归")
print("=" * 60)


class MyLogisticRegression:
    """自主实现的逻辑回归算法"""

    def __init__(self, learning_rate=0.01, n_iter=1000, lambda_reg=0.01):
        """
        初始化逻辑回归模型

        参数:
        learning_rate: 学习率
        n_iter: 迭代次数
        lambda_reg: L2正则化系数
        """
        self.lr = learning_rate
        self.n_iter = n_iter
        self.lambda_reg = lambda_reg
        self.weights = None
        self.bias = None
        self.loss_history = []

    def _sigmoid(self, z):
        """Sigmoid激活函数（数值稳定版本）"""
        # 防止数值溢出
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _compute_loss(self, y, y_pred):
        """计算交叉熵损失（含L2正则化）"""
        eps = 1e-15  # 防止log(0)
        y_pred = np.clip(y_pred, eps, 1 - eps)

        # 交叉熵损失
        ce_loss = -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))

        # L2正则化项
        if self.weights is not None:
            l2_loss = 0.5 * self.lambda_reg * np.sum(self.weights ** 2)
            return ce_loss + l2_loss
        return ce_loss

    def fit(self, X, y, verbose=True):
        """
        使用梯度下降训练模型

        参数:
        X: 特征矩阵 (n_samples, n_features)
        y: 标签向量 (n_samples,)
        verbose: 是否显示训练过程
        """
        n_samples, n_features = X.shape

        # 初始化参数
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        print(f"开始梯度下降训练: 样本数={n_samples}, 特征数={n_features}")
        print(f"超参数: 学习率={self.lr}, 迭代次数={self.n_iter}, 正则化系数={self.lambda_reg}")

        # 梯度下降迭代
        for i in range(self.n_iter):
            # 前向传播
            linear = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear)

            # 计算损失
            loss = self._compute_loss(y, y_pred)
            self.loss_history.append(loss)

            # 计算梯度
            error = y_pred - y
            dw = (1 / n_samples) * np.dot(X.T, error) + (self.lambda_reg / n_samples) * self.weights
            db = (1 / n_samples) * np.sum(error)

            # 更新参数
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            # 每100次迭代打印一次损失
            if verbose and i % 100 == 0:
                print(f"迭代 {i:4d}/{self.n_iter}, 损失: {loss:.6f}")

            # 简单的学习率衰减
            if i % 500 == 0 and i > 0:
                self.lr *= 0.95

        print(f"训练完成，最终损失: {loss:.6f}")

        return self

    def predict_proba(self, X):
        """预测概率"""
        linear = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear)

    def predict(self, X, threshold=0.5):
        """预测类别"""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

    def get_params(self):
        """获取模型参数"""
        return {
            'weights': self.weights,
            'bias': self.bias,
            'loss_history': self.loss_history
        }


# ==================== 7. 自主实现决策树 ====================
print("\n" + "=" * 60)
print("7. 自主实现决策树（CART算法）")
print("=" * 60)


class TreeNode:
    """决策树节点类"""

    def __init__(self, feature_idx=None, threshold=None, left=None, right=None,
                 value=None, gini=None, n_samples=None):
        self.feature_idx = feature_idx  # 分裂特征索引
        self.threshold = threshold  # 分裂阈值
        self.left = left  # 左子树
        self.right = right  # 右子树
        self.value = value  # 叶节点的类别（如果为叶节点）
        self.gini = gini  # 节点的基尼系数
        self.n_samples = n_samples  # 节点样本数


class MyDecisionTree:
    """自主实现的CART决策树分类器"""

    def __init__(self, max_depth=5, min_samples_split=2, min_impurity_decrease=0.0):
        """
        初始化决策树

        参数:
        max_depth: 最大深度
        min_samples_split: 分裂所需最小样本数
        min_impurity_decrease: 最小不纯度减少量
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_impurity_decrease = min_impurity_decrease
        self.root = None
        self.feature_importances_ = None

    def _gini(self, y):
        """计算基尼不纯度"""
        if len(y) == 0:
            return 0

        # 计算每个类别的比例
        unique, counts = np.unique(y, return_counts=True)
        proportions = counts / len(y)

        # 基尼系数: 1 - Σ(p_i^2)
        gini = 1 - np.sum(proportions ** 2)
        return gini

    def _weighted_gini(self, y_left, y_right):
        """计算加权基尼系数"""
        n_left, n_right = len(y_left), len(y_right)
        n_total = n_left + n_right

        if n_total == 0:
            return 0

        gini_left = self._gini(y_left)
        gini_right = self._gini(y_right)

        weighted_gini = (n_left / n_total) * gini_left + (n_right / n_total) * gini_right
        return weighted_gini

    def _best_split(self, X, y):
        """寻找最佳分裂特征和阈值"""
        n_samples, n_features = X.shape
        best_gini = float('inf')
        best_feature = None
        best_threshold = None

        # 当前节点的基尼系数
        current_gini = self._gini(y)

        # 遍历所有特征
        for feature_idx in range(n_features):
            # 获取该特征的所有唯一值作为候选阈值
            feature_values = np.unique(X[:, feature_idx])

            # 如果特征值太少，跳过
            if len(feature_values) < 2:
                continue

            # 遍历所有候选阈值
            for i in range(len(feature_values) - 1):
                # 取相邻值的中间值作为阈值
                threshold = (feature_values[i] + feature_values[i + 1]) / 2

                # 根据阈值分裂数据
                left_mask = X[:, feature_idx] <= threshold
                right_mask = ~left_mask

                y_left = y[left_mask]
                y_right = y[right_mask]

                # 检查分裂后的样本数是否满足最小要求
                if len(y_left) < self.min_samples_split or len(y_right) < self.min_samples_split:
                    continue

                # 计算加权基尼系数
                weighted_gini = self._weighted_gini(y_left, y_right)

                # 计算不纯度减少量
                impurity_decrease = current_gini - weighted_gini

                # 检查是否满足最小不纯度减少要求
                if impurity_decrease < self.min_impurity_decrease:
                    continue

                # 更新最佳分裂
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold, best_gini

    def _build_tree(self, X, y, depth=0):
        """递归构建决策树"""
        n_samples = len(y)

        # 创建节点
        node = TreeNode(
            n_samples=n_samples,
            gini=self._gini(y)
        )

        # 停止条件检查
        if (depth >= self.max_depth or
                n_samples < self.min_samples_split * 2 or
                len(np.unique(y)) == 1):
            # 创建叶节点：类别为出现最多的类别
            if len(y) > 0:
                unique, counts = np.unique(y, return_counts=True)
                node.value = unique[np.argmax(counts)]
            return node

        # 寻找最佳分裂
        feature_idx, threshold, gini = self._best_split(X, y)

        # 如果没有找到合适的分裂，则创建叶节点
        if feature_idx is None:
            unique, counts = np.unique(y, return_counts=True)
            node.value = unique[np.argmax(counts)]
            return node

        # 记录分裂信息
        node.feature_idx = feature_idx
        node.threshold = threshold

        # 根据分裂条件划分数据
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask

        # 递归构建左右子树
        node.left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return node

    def fit(self, X, y):
        """训练决策树"""
        print(f"开始构建决策树: 样本数={len(y)}, 特征数={X.shape[1]}")
        print(f"超参数: 最大深度={self.max_depth}, 最小分裂样本数={self.min_samples_split}")

        self.root = self._build_tree(X, y)

        # 计算特征重要性
        self._compute_feature_importances(X.shape[1])

        print("决策树构建完成")
        return self

    def _compute_feature_importances(self, n_features):
        """计算特征重要性（基于基尼不纯度减少）"""
        importances = np.zeros(n_features)

        # 递归遍历树，累加特征重要性
        def traverse(node):
            if node is None or node.value is not None:
                return

            if node.feature_idx is not None:
                # 计算不纯度减少量
                if node.left and node.right:
                    impurity_decrease = (
                            node.gini -
                            (node.left.n_samples / node.n_samples) * node.left.gini -
                            (node.right.n_samples / node.n_samples) * node.right.gini
                    )

                    # 加权累加
                    importances[node.feature_idx] += impurity_decrease * node.n_samples

            traverse(node.left)
            traverse(node.right)

        traverse(self.root)

        # 归一化
        if importances.sum() > 0:
            importances /= importances.sum()

        self.feature_importances_ = importances

    def _predict_single(self, x, node):
        """预测单个样本"""
        # 到达叶节点
        if node.value is not None:
            return node.value

        # 根据分裂条件选择路径
        if x[node.feature_idx] <= node.threshold:
            return self._predict_single(x, node.left)
        else:
            return self._predict_single(x, node.right)

    def predict(self, X):
        """批量预测"""
        n_samples = X.shape[0]
        predictions = np.zeros(n_samples, dtype=int)

        for i in range(n_samples):
            predictions[i] = self._predict_single(X[i], self.root)

        return predictions

    def get_depth(self):
        """获取树的深度"""

        def max_depth(node):
            if node is None or node.value is not None:
                return 0
            return 1 + max(max_depth(node.left), max_depth(node.right))

        return max_depth(self.root)


# ==================== 8. 自主实现KNN ====================
print("\n" + "=" * 60)
print("8. 自主实现K近邻算法（KNN）")
print("=" * 60)


class MyKNN:
    """自主实现的K近邻分类器"""

    def __init__(self, n_neighbors=5, p=2):
        """
        初始化KNN模型

        参数:
        n_neighbors: 邻居数量
        p: 距离度量（1:曼哈顿距离，2:欧氏距离）
        """
        self.n_neighbors = n_neighbors
        self.p = p
        self.X_train = None
        self.y_train = None

    def _distance(self, x1, x2):
        """计算两个样本之间的距离"""
        if self.p == 1:  # 曼哈顿距离
            return np.sum(np.abs(x1 - x2))
        elif self.p == 2:  # 欧氏距离
            return np.sqrt(np.sum((x1 - x2) ** 2))
        else:  # 闵可夫斯基距离
            return np.sum(np.abs(x1 - x2) ** self.p) ** (1 / self.p)

    def fit(self, X, y):
        """训练KNN模型（只需存储训练数据）"""
        self.X_train = X
        self.y_train = y
        print(f"KNN训练完成，存储了 {len(X)} 个训练样本")
        return self

    def predict(self, X):
        """预测类别"""
        n_samples = X.shape[0]
        predictions = np.zeros(n_samples, dtype=int)

        # 对每个测试样本
        for i in range(n_samples):
            distances = []

            # 计算与所有训练样本的距离
            for j in range(len(self.X_train)):
                dist = self._distance(X[i], self.X_train[j])
                distances.append((dist, self.y_train[j]))

            # 按距离排序
            distances.sort(key=lambda x: x[0])

            # 取最近的k个邻居
            neighbors = distances[:self.n_neighbors]

            # 统计邻居的类别
            neighbor_labels = [label for _, label in neighbors]
            counts = np.bincount(neighbor_labels)

            # 选择出现次数最多的类别
            predictions[i] = np.argmax(counts)

        return predictions


# ==================== 9. 模型训练与评估 ====================
print("\n" + "=" * 60)
print("9. 模型训练与评估")
print("=" * 60)


def train_and_evaluate(model, model_name, X_train, X_test, y_train, y_test):
    """训练并评估模型"""
    print(f"\n{'=' * 40}")
    print(f"评估 {model_name}")
    print(f"{'=' * 40}")

    # 训练模型
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time

    # 预测
    start_time = time.time()

    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)
        y_pred = model.predict(X_test)
    else:
        y_pred = model.predict(X_test)
        y_pred_proba = None

    predict_time = time.time() - start_time

    # 计算评估指标
    accuracy = Metrics.accuracy(y_test, y_pred)
    precision = Metrics.precision(y_test, y_pred)
    recall = Metrics.recall(y_test, y_pred)
    f1 = Metrics.f1_score(y_test, y_pred)

    # 计算AUC（如果有概率预测）
    if y_pred_proba is not None:
        auc, _, _, _ = Metrics.roc_auc(y_test, y_pred_proba)
    else:
        auc = None

    # 计算混淆矩阵
    cm, _ = Metrics.confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # 打印结果
    print(f"训练时间: {train_time:.2f}秒")
    print(f"预测时间: {predict_time:.2f}秒")
    print(f"准确率: {accuracy:.4f}")
    print(f"精确率: {precision:.4f}")
    print(f"召回率: {recall:.4f}")
    print(f"F1分数: {f1:.4f}")
    if auc is not None:
        print(f"AUC分数: {auc:.4f}")
    print(f"混淆矩阵 - TN:{tn}, FP:{fp}, FN:{fn}, TP:{tp}")

    # 保存结果
    result = {
        'name': model_name,
        'model': model,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'train_time': train_time,
        'predict_time': predict_time,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'confusion_matrix': cm
    }

    return result


# 训练和评估多个模型
results = []

# 1. 训练逻辑回归模型
print("\n>>> 训练逻辑回归模型 <<<")
lr_model = MyLogisticRegression(
    learning_rate=0.1,
    n_iter=500,
    lambda_reg=0.1
)
lr_result = train_and_evaluate(lr_model, "自主逻辑回归", X_train, X_test, y_train, y_test)
results.append(lr_result)

print("\n" + "=" * 60)
print("代码执行完毕！")
print("=" * 60)